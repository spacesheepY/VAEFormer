import torch
import torch.nn as nn

from .ResNet2D import Encoder2D
from .ResNet3D import DecoderPlus, Encoder3D


class Condition(nn.Module):
    """Encode both projections and backproject their multiscale features."""

    def __init__(self, backprojector):
        super().__init__()
        self.encoder1 = Encoder2D()
        self.encoder2 = Encoder2D()
        self.backprojector = backprojector((2, 4, 8, 16, 32))
        self.init_parameters()

    def init_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(module.weight, 1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, projections):
        view0 = self.encoder1(projections[:, :, 0])
        view1 = self.encoder2(projections[:, :, 1])
        return [self.backprojector(first, second) for first, second in zip(view0, view1)]


class LRIG(nn.Module):
    """Conditional dual-latent VAE with separate bone and soft-tissue decoders."""

    def __init__(self, backprojector, hu_min, hu_max, *, z_size=512):
        super().__init__()
        self.hu_min = float(hu_min)
        self.hu_range = float(hu_max - hu_min)
        self.encoder = Encoder3D(z_size=z_size)
        self.decoder_bone = DecoderPlus(z_size=z_size, shape=self.encoder.shape)
        self.decoder_soft = DecoderPlus(z_size=z_size, shape=self.encoder.shape)
        # Preserve the original attribute name for checkpoint loading.
        self.condtion = Condition(backprojector)
        prior_in_ch = self.condtion.encoder1.channel_list[-1]
        self.prior_net = nn.Sequential(
            nn.Linear(prior_in_ch, z_size),
            nn.LayerNorm(z_size),
            nn.ReLU(True),
            nn.Linear(z_size, 4 * z_size),
        )
        self.init_parameters()

    def init_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv3d, nn.Linear)):
                nn.init.xavier_normal_(module.weight, 1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def reparametrize(mu, logvar):
        std = logvar.mul(0.5).exp_()
        return torch.empty_like(std).normal_().mul(std).add_(mu)

    def prior(self, features):
        pooled = features[-1].mean(dim=(2, 3, 4))
        mu_bone, logvar_bone, mu_soft, logvar_soft = self.prior_net(pooled).chunk(4, dim=1)
        return (mu_bone, mu_soft), (logvar_bone.clamp(-8.0, 8.0), logvar_soft.clamp(-8.0, 8.0))

    def forward(self, ct, projections):
        features = self.condtion(projections)
        prior_mus, prior_logvars = self.prior(features)
        mu_bone, logvar_bone, mu_soft, logvar_soft = self.encoder(ct)
        bone = self.decoder_bone(self.reparametrize(mu_bone, logvar_bone), features)
        soft = self.decoder_soft(self.reparametrize(mu_soft, logvar_soft), features)
        return (
            bone + soft,
            (bone, soft),
            (mu_bone, mu_soft),
            (logvar_bone, logvar_soft),
            prior_mus,
            prior_logvars,
        )

    def generate(self, projections, return_components=False, deterministic=True):
        """Provide the projection-conditioned LR volume used to train SR-Net."""
        features = self.condtion(projections)
        means, logvars = self.prior(features)
        z_bone, z_soft = means if deterministic else tuple(
            self.reparametrize(mu, logvar) for mu, logvar in zip(means, logvars)
        )
        bone = self.decoder_bone(z_bone, features)
        soft = self.decoder_soft(z_soft, features)
        reconstruction = bone + soft
        if return_components:
            return reconstruction, bone, soft
        return reconstruction
