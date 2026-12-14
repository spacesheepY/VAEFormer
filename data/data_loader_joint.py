from pathlib import Path

import numpy as np
import torch

from .data_loader_LRIG import LRIGDataset


class JointDataset(LRIGDataset):
    """Add 128³ CT and its two detector views for joint LRIG and SR training.

    The ``lat`` and ``sag`` keys preserve the legacy model input names. Their
    order follows the saved projections for both LIDC (AP, LR) and BONE
    (FRT/AP, LAT/LR).
    """

    def __init__(self, paths):
        super().__init__(paths)
        self.ct_gt_path = Path(paths["ct_gt"])
        self.proj_sr_path = Path(paths["proj_sr"])

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        filename = sample["file"]
        proj_sr = np.load(self.proj_sr_path / filename).astype(np.float32)
        if proj_sr.ndim != 3 or proj_sr.shape[0] < 2:
            raise ValueError(f"Expected proj_sr shape (2, H, W) for {filename}, got {proj_sr.shape}")

        ct_gt = np.load(self.ct_gt_path / filename).astype(np.float32)
        sample.update(
            lat=torch.from_numpy(proj_sr[0:1]),
            sag=torch.from_numpy(proj_sr[1:2]),
            ct_gt=torch.from_numpy(ct_gt[None, ...]),
        )
        return sample
