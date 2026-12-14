from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class LRIGDataset(Dataset):
    """Load 64³ CT and paired projections for LRIG warm-up."""

    def __init__(self, paths):
        self.ct_input_path = Path(paths["ct_input"])
        self.proj_input_path = Path(paths["proj_input"])
        split_file = Path(paths["split_path"]) / "train.txt"
        self.files = split_file.read_text(encoding="utf-8").splitlines()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        filename = self.files[index]
        ct_input = np.load(self.ct_input_path / filename).astype(np.float32)
        proj_input = np.load(self.proj_input_path / filename).astype(np.float32)
        return {
            "ct_input": torch.from_numpy(ct_input[None, ...]),
            "proj_input": torch.from_numpy(proj_input[None, ...]),
            "file": filename,
        }
