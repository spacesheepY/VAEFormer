"""Training settings for the paper objectives on LIDC and BONE."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 123456
    num_workers: int = 4
    save_interval: int = 5
    latent_size: int = 512

    warmup_epochs: int = 100
    warmup_batch_size: int = 4
    warmup_learning_rate: float = 5e-4
    warmup_eta_min_ratio: float = 0.05
    joint_epochs: int = 200
    joint_batch_size: int = 1
    joint_learning_rate: float = 1e-4
    joint_eta_min_ratio: float = 0.05
    ema_decay: float = 0.999
    grad_clip_norm: float = 5.0

    kl_weight: float = 10.0
    kl_anneal_epochs: int = 10
    lrig_bone_threshold_hu: float = 500.0
    lrig_tissue_temperature_hu: float = 150.0
    lrig_full_recon_weight: float = 0.10
    lrig_sr_grad_scale: float = 0.10

    sr_bone_threshold_hu: float = 300.0
    sr_tissue_temperature_hu: float = 80.0
    sr_residual_weight: float = 0.25
    sr_gate_weight: float = 0.20


# Default LRIG EMA epochs used to start joint training.
PHASE_B_LRIG_EPOCH = {"LIDC": 100, "BONE": 44}
