import torch.nn as nn

from configs import knee_geometry, lidc_geometry

from .LRIG_Net import LRIG
from .SR_Net import SR_Net
from .cone_beam_backprojection_bone import KneeBiplaneConeBeamBackprojector
from .cone_beam_backprojection_lidc import LIDCConeBeamBackprojector


class VAEFormer(nn.Module):
    """LRIG and SR-Net training model for LIDC or BONE/KneeBiplane."""

    def __init__(
        self, dataset, *, latent_size=512, use_checkpoint=True,
        bone_threshold_hu=300.0, tissue_temperature_hu=80.0, lrig_sr_grad_scale=0.1,
    ):
        super().__init__()
        dataset = dataset.upper()
        if dataset == "LIDC":
            geometry = lidc_geometry
            backprojector = LIDCConeBeamBackprojector
        elif dataset == "BONE":
            geometry = knee_geometry
            backprojector = KneeBiplaneConeBeamBackprojector
        else:
            raise ValueError(f"Expected dataset 'LIDC' or 'BONE', got {dataset!r}")
        hu_min, hu_max = geometry.CT_HU_MIN, geometry.CT_HU_MAX
        self.lrig = LRIG(backprojector, hu_min, hu_max, z_size=latent_size)
        self.lrig_sr_grad_scale = float(lrig_sr_grad_scale)
        self.sr = SR_Net(
            backprojector, hu_min, hu_max,
            use_checkpoint=use_checkpoint,
            bone_threshold_hu=bone_threshold_hu,
            tissue_temperature_hu=tissue_temperature_hu,
        )

    @property
    def output_device(self):
        return next(self.sr.tissue_bottleneck.parameters()).device

    def set_decoder_device(self, device):
        self.sr.set_decoder_device(device)
        return self

    def forward_lrig(self, lr_ct, lr_projs):
        return self.lrig(lr_ct, lr_projs)

    def forward_sr(self, lr_pred, lat, sag, components=None, return_aux=False):
        if self.training and self.lrig_sr_grad_scale != 1.0:
            # The SR loss refines LRIG without overwhelming the LRIG objective.
            detached = lr_pred.detach()
            lr_pred = detached + self.lrig_sr_grad_scale * (lr_pred - detached)
        return self.sr(lr_pred, lat, sag, components=components, return_aux=return_aux)

    def forward(self, lr_ct, lr_projs, lat, sag):
        lr_pred, *_ = self.forward_lrig(lr_ct, lr_projs)
        prior_pred, prior_bone, prior_soft = self.lrig.generate(lr_projs, return_components=True)
        sr_pred = self.forward_sr(prior_pred, lat, sag, components=(prior_bone, prior_soft))
        return lr_pred, sr_pred
