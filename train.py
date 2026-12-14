"""Train the two-phase VAEFormer on prepared LIDC or BONE arrays."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import logging
from pathlib import Path
import random

import numpy as np
import torch

from configs import knee_geometry, lidc_geometry
from configs.data_config import training_paths
from configs.train_config import PHASE_B_LRIG_EPOCH, TrainConfig


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main():
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.upper, choices=("LIDC", "BONE"))
    parser.add_argument("--data-root", type=Path,
                        help="Dataset root containing CT/input, CT/target, proj/input and proj/target.")
    parser.add_argument("--split-root", type=Path,
                        help="Override the directory used to read train.txt.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results",
                        help="Root for dataset-specific checkpoints and TensorBoard training logs.")
    parser.add_argument("--device", help="Primary PyTorch device. Defaults to cuda:0 when available.")
    parser.add_argument("--decoder-device",
                        help="Device for the SR decoder. Defaults to another CUDA device when available.")
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--warmup-epochs", type=_positive_int, default=defaults.warmup_epochs)
    parser.add_argument("--joint-epochs", type=_positive_int, default=defaults.joint_epochs)
    parser.add_argument("--warmup-batch-size", type=_positive_int, default=defaults.warmup_batch_size)
    parser.add_argument("--joint-batch-size", type=_positive_int, default=defaults.joint_batch_size)
    parser.add_argument("--phase-b-lrig-checkpoint", type=Path,
                        help="Optional standalone LRIG checkpoint used to start joint training.")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.phase_b_lrig_checkpoint is not None:
        args.phase_b_lrig_checkpoint = args.phase_b_lrig_checkpoint.expanduser().resolve()
        if not args.phase_b_lrig_checkpoint.is_file():
            parser.error(f"LRIG checkpoint does not exist: {args.phase_b_lrig_checkpoint}")

    from torch.utils.tensorboard import SummaryWriter
    from models.VAEFormer import VAEFormer
    from trainer import train

    config = replace(
        defaults,
        num_workers=args.num_workers,
        warmup_epochs=args.warmup_epochs,
        joint_epochs=args.joint_epochs,
        warmup_batch_size=args.warmup_batch_size,
        joint_batch_size=args.joint_batch_size,
    )
    paths = training_paths(args.dataset, args.data_root, args.split_root)
    geometry = lidc_geometry if args.dataset == "LIDC" else knee_geometry
    hu_range = (geometry.CT_HU_MIN, geometry.CT_HU_MAX)
    phase_b_lrig_epoch = min(config.warmup_epochs, PHASE_B_LRIG_EPOCH[args.dataset])

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _seed_everything(config.seed)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    model = VAEFormer(
        dataset=args.dataset, latent_size=config.latent_size, use_checkpoint=True,
        bone_threshold_hu=config.sr_bone_threshold_hu,
        tissue_temperature_hu=config.sr_tissue_temperature_hu,
        lrig_sr_grad_scale=config.lrig_sr_grad_scale,
    ).to(device)
    decoder_device = torch.device(args.decoder_device) if args.decoder_device else None
    if decoder_device is None and device.type == "cuda" and torch.cuda.device_count() > 1:
        decoder_device = torch.device("cuda", 1 if device.index == 0 else 0)
    if decoder_device is not None:
        model.set_decoder_device(decoder_device)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output.expanduser().resolve() / args.dataset / timestamp
    output_dir.mkdir(parents=True)
    run_config = {
        **asdict(config),
        "dataset": args.dataset,
        "paths": {name: str(path) for name, path in paths.items()},
        "device": str(device),
        "decoder_device": str(decoder_device or device),
    }
    if args.phase_b_lrig_checkpoint is None:
        run_config["phase_b_lrig_epoch"] = phase_b_lrig_epoch
    else:
        run_config["phase_b_lrig_checkpoint"] = str(args.phase_b_lrig_checkpoint)
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    logging.info("Training %s on %s. Output: %s", args.dataset, device, output_dir)
    with SummaryWriter(str(output_dir / "runs")) as writer:
        train(
            model, config, paths, device, hu_range, output_dir, writer,
            phase_b_lrig_epoch, args.phase_b_lrig_checkpoint,
        )


if __name__ == "__main__":
    main()
