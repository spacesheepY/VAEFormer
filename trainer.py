"""LRIG warm-up followed by joint LRIG and SR optimization."""

import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.data_loader_LRIG import LRIGDataset
from data.data_loader_joint import JointDataset
from data.training_inputs import LRIGInputs, SRInputs
from losses import joint_loss, lrig_loss, tissue_aware_sr_loss


class ModelEMA:
    """Track smoothed weights with the original decay warm-up."""

    def __init__(self, model, decay):
        self.decay = decay
        self.updates = 0
        self.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[name].mul_(decay).add_(value, alpha=1.0 - decay)
            else:
                self.shadow[name].copy_(value)


def _optimizer_and_scheduler(module, learning_rate, epochs, eta_min_ratio):
    optimizer = torch.optim.Adam(module.parameters(), lr=learning_rate, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * eta_min_ratio,
    )
    return optimizer, scheduler


def _save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _sr_loss(model, batch, projections, config, device, hu_range):
    prior_ct, prior_bone, prior_soft = model.lrig.generate(
        projections, return_components=True, deterministic=True,
    )
    inputs = SRInputs.from_batch(batch)
    prediction, aux = model.forward_sr(
        prior_ct, inputs.view0.to(device), inputs.view1.to(device),
        components=(prior_bone, prior_soft), return_aux=True,
    )
    target = inputs.reference_ct.to(model.output_device)
    return tissue_aware_sr_loss(prediction.float(), target, aux, config, hu_range)


def _run_epoch(model, loader, optimizers, ema, config, device, hu_range, epoch, joint):
    model.train()
    running_lrig = 0.0
    running_sr = 0.0
    for batch in tqdm(loader, desc=f"Epoch {epoch} training"):
        inputs = LRIGInputs.from_batch(batch, device)
        lrig_objective = lrig_loss(
            inputs.reference_ct, model.forward_lrig(inputs.reference_ct, inputs.projections),
            config, epoch, hu_min=model.lrig.hu_min, hu_scale=model.lrig.hu_range,
        )
        total_loss = lrig_objective

        if joint:
            sr_objective = _sr_loss(model, batch, inputs.projections, config, device, hu_range)
            total_loss = joint_loss(lrig_objective, sr_objective)

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if config.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.lrig.parameters(), config.grad_clip_norm)
            if joint:
                torch.nn.utils.clip_grad_norm_(model.sr.parameters(), config.grad_clip_norm)
        for optimizer in optimizers:
            optimizer.step()
        ema.update(model if joint else model.lrig)

        running_lrig += lrig_objective.detach().item()
        if joint:
            running_sr += sr_objective.detach().item()

    return running_lrig / len(loader), running_sr / len(loader)


def train(
    model, config, paths, device, hu_range, output_dir, writer,
    phase_b_lrig_epoch, phase_b_lrig_checkpoint=None,
):
    loader_args = {
        "shuffle": True,
        "drop_last": True,
        "pin_memory": device.type == "cuda",
        "num_workers": config.num_workers,
    }
    warmup_loader = DataLoader(LRIGDataset(paths), batch_size=config.warmup_batch_size, **loader_args)
    joint_loader = DataLoader(JointDataset(paths), batch_size=config.joint_batch_size, **loader_args)
    if not len(warmup_loader) or not len(joint_loader):
        raise ValueError("The training split must contain at least one full batch for each phase.")

    warmup_optimizer, warmup_scheduler = _optimizer_and_scheduler(
        model.lrig, config.warmup_learning_rate, config.warmup_epochs, config.warmup_eta_min_ratio,
    )
    warmup_ema = ModelEMA(model.lrig, config.ema_decay)
    logging.info(
        "LRIG warm-up: %d epochs, %d batches per epoch", config.warmup_epochs, len(warmup_loader),
    )
    for epoch in range(1, config.warmup_epochs + 1):
        lrig_loss, _ = _run_epoch(
            model, warmup_loader, (warmup_optimizer,), warmup_ema,
            config, device, hu_range, epoch, joint=False,
        )
        warmup_scheduler.step()
        writer.add_scalar("stage3/lrig_loss", lrig_loss, epoch - 1)
        logging.info("Epoch %d train: LRIG=%.6f", epoch, lrig_loss)
        if epoch % config.save_interval == 0 or epoch in (phase_b_lrig_epoch, config.warmup_epochs):
            _save_checkpoint(output_dir / f"LRIG_warmup_epoch_{epoch:03d}.pt", {
                "model_state_dict": model.lrig.state_dict(),
                "ema_model_state_dict": warmup_ema.shadow,
                "optimizer_state_dict": warmup_optimizer.state_dict(),
                "epoch": epoch,
                "phase": "warmup",
            })

    if phase_b_lrig_checkpoint is None:
        phase_b_lrig_checkpoint = output_dir / f"LRIG_warmup_epoch_{phase_b_lrig_epoch:03d}.pt"
    checkpoint = torch.load(phase_b_lrig_checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("ema_model_state_dict")
    if state is None:
        state = checkpoint.get("model_state_dict", checkpoint)
    model.lrig.load_state_dict(state)
    logging.info("Joint training loaded LRIG weights from %s", phase_b_lrig_checkpoint)
    del checkpoint, state
    del warmup_ema, warmup_optimizer, warmup_scheduler

    joint_lrig_optimizer, joint_lrig_scheduler = _optimizer_and_scheduler(
        model.lrig, config.joint_learning_rate, config.joint_epochs, config.joint_eta_min_ratio,
    )
    sr_optimizer, sr_scheduler = _optimizer_and_scheduler(
        model.sr, config.joint_learning_rate, config.joint_epochs, config.joint_eta_min_ratio,
    )
    joint_ema = ModelEMA(model, config.ema_decay)
    final_epoch = config.warmup_epochs + config.joint_epochs
    logging.info(
        "Joint LRIG and SR: %d epochs, %d batches per epoch", config.joint_epochs, len(joint_loader),
    )
    for epoch in range(config.warmup_epochs + 1, final_epoch + 1):
        lrig_loss, sr_loss = _run_epoch(
            model, joint_loader, (joint_lrig_optimizer, sr_optimizer), joint_ema,
            config, device, hu_range, epoch, joint=True,
        )
        joint_lrig_scheduler.step()
        sr_scheduler.step()
        writer.add_scalar("stage3/lrig_loss", lrig_loss, epoch - 1)
        writer.add_scalar("stage3/sr_loss", sr_loss, epoch - 1)
        logging.info("Epoch %d train: LRIG=%.6f, SR=%.6f", epoch, lrig_loss, sr_loss)
        if epoch % config.save_interval == 0 or epoch == final_epoch:
            _save_checkpoint(output_dir / f"Joint_epoch_{epoch:03d}.pt", {
                "model_state_dict": model.state_dict(),
                "ema_model_state_dict": joint_ema.shadow,
                "optimizer_lrig_state_dict": joint_lrig_optimizer.state_dict(),
                "optimizer_sr_state_dict": sr_optimizer.state_dict(),
                "epoch": epoch,
                "phase": "joint",
            })
