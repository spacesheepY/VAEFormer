"""Map the original DataLoader keys to the two training-stage inputs."""

from typing import NamedTuple

from torch import Tensor


class LRIGInputs(NamedTuple):
    """Reference CT [B, 1, 64, 64, 64] and projections [B, 1, 2, 64, 64]."""

    reference_ct: Tensor
    projections: Tensor

    @classmethod
    def from_batch(cls, batch, device):
        return cls(batch["ct_input"].to(device), batch["proj_input"].to(device))


class SRInputs(NamedTuple):
    """Two detector views [B, 1, 128, 128] and reference CT [B, 1, 128, 128, 128]."""

    view0: Tensor
    view1: Tensor
    reference_ct: Tensor

    @classmethod
    def from_batch(cls, batch):
        # The original keys lat/sag identify stored view 0 and view 1.
        return cls(batch["lat"], batch["sag"], batch["ct_gt"])
