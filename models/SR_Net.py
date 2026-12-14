# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.nets.swin_unetr import SwinTransformer as SwinViT
from monai.utils import ensure_tuple_rep

from .ResNet3D import Up


class Encoder2D(nn.Module):
    def __init__(self, in_channels_2D, feature_size_2D):
        super(Encoder2D, self).__init__()

        self.sfe_2D_conv1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels_2D, out_channels=feature_size_2D // 2, kernel_size=3, padding=1, stride=1),
            nn.GroupNorm(num_groups=min(8, feature_size_2D // 2), num_channels=feature_size_2D // 2),
            nn.ReLU(inplace=True)
        )

        self.sfe_2D_conv2 = nn.Sequential(
            nn.Conv2d(in_channels=feature_size_2D // 2, out_channels=feature_size_2D, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=min(8, feature_size_2D), num_channels=feature_size_2D),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        f1 = self.sfe_2D_conv1(x)
        f2 = self.sfe_2D_conv2(f1)

        return f1, f2


class DepthwiseResidual3D(nn.Module):
    """Memory-friendly residual block for full-resolution 3D refinement."""

    def __init__(self, channels, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv3d(
            channels, channels, kernel_size=3, padding=dilation,
            dilation=dilation, groups=channels, bias=False
        )
        self.norm = nn.GroupNorm(num_groups=min(4, channels), num_channels=channels)
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.pointwise(x)
        return self.act(x + residual)


class TissueDetailHead(nn.Module):
    """Lightweight residual head used separately for bone and soft tissue."""

    def __init__(self, in_channels, hidden_channels=8, dilations=(1, 2)):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(4, hidden_channels), num_channels=hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[
            DepthwiseResidual3D(hidden_channels, dilation=d) for d in dilations
        ])
        self.out = nn.Conv3d(hidden_channels, 1, kernel_size=1, bias=True)
        # Keep the original stable initialization: start exactly from the
        # trilinearly upsampled LRIG volume, then learn tissue-specific detail.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.blocks(self.in_proj(x)))


class SR_Net(nn.Module):
    def __init__(
        self, backprojector, hu_min, hu_max, *, use_checkpoint=True,
        bone_threshold_hu=300.0, tissue_temperature_hu=80.0,
    ):
        super().__init__()
        in_channels_3D = 1
        in_channels_2D = 1
        feature_size_3D = 4
        feature_size_2D = 8
        embed_dim = 16

        patch_size_3D = ensure_tuple_rep(1, 3)
        window_size_3D = ensure_tuple_rep(4, 3)

        patch_size_2D = ensure_tuple_rep(1, 2)
        window_size_2D = ensure_tuple_rep(8, 2)

        self.decoder_device = None
        self.output_device = None
        self.bone_threshold_hu = float(bone_threshold_hu)
        self.tissue_temperature_hu = float(tissue_temperature_hu)
        self.hu_min = float(hu_min)
        self.hu_range = float(hu_max - hu_min)
        self.backprojector = backprojector((4, 8, 16, 32, 64, 128))

        ##############################
        # Shallow Feature Extraction #
        ##############################
        self.sfe_3D = nn.Conv3d(in_channels=in_channels_3D, out_channels=feature_size_3D,
                                kernel_size=3, stride=1, padding=1)

        self.sfe_2D_lat = Encoder2D(in_channels_2D, feature_size_2D)
        self.sfe_2D_sag = Encoder2D(in_channels_2D, feature_size_2D)


        ##############################
        #   Deep Feature Extraction  #
        ##############################
        self.swinViT3D = SwinViT(
            in_chans=feature_size_3D,
            embed_dim=embed_dim,
            window_size=window_size_3D,
            patch_size=patch_size_3D,
            depths=[2, 4, 4, 2],
            num_heads=[2, 4, 8, 16],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )

        self.swinViT2D_lat = SwinViT(
            in_chans=feature_size_2D,
            embed_dim=embed_dim,
            window_size=window_size_2D,
            patch_size=patch_size_2D,
            depths=[2, 4, 4, 2],
            num_heads=[2, 4, 8, 16],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=2,
        )

        self.swinViT2D_sag = SwinViT(
            in_chans=feature_size_2D,
            embed_dim=embed_dim,
            window_size=window_size_2D,
            patch_size=patch_size_2D,
            depths=[2, 4, 4, 2],
            num_heads=[2, 4, 8, 16],
            mlp_ratio=2.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=2,
        )

        ####################################
        #   Upsampling and Residual Block  #
        ####################################

        self.se_0 = SENet(in_channel=embed_dim * (2**1 + 2**3))
        self.se_1 = SENet(in_channel=embed_dim * 2**4)
        self.se_2 = SENet(in_channel=embed_dim * (2**4 + 2**3))
        self.se_3 = SENet(in_channel=embed_dim * 2**5)
        self.se_4 = SENet(in_channel=embed_dim * 2**5)

        self.unsampling4 = Up(embed_dim * 2**5, embed_dim * 2**4)
        self.unsampling3 = Up(embed_dim * 2**5, embed_dim * 2**4)
        self.unsampling2 = Up(embed_dim * (2**4 + 2**3), embed_dim * (2**3 + 2**2))
        self.unsampling1 = Up(embed_dim * 2**4, embed_dim * 2**3)


        ##############################
        #     Feature Extraction     #
        ##############################
        self.decoder1 = Up(embed_dim * (2**3 + 2**1), embed_dim * (2**2 + 2**0))

        final_channels = embed_dim * (2**2 + 2**0) + feature_size_2D // 2

        # Keep these parameters for strict loading of the original checkpoints.
        # The trained dual-tissue path uses the tissue heads below.
        self.decoder2 = nn.Conv3d(
            final_channels, in_channels_3D, kernel_size=1, stride=1
        )
        nn.init.zeros_(self.decoder2.weight)
        nn.init.zeros_(self.decoder2.bias)

        # New Stage-2 design: a shared low-channel bottleneck followed by two
        # independent residual heads. Bone receives explicit edge/Laplacian
        # cues; soft tissue receives a complementary smooth tissue gate.
        tissue_feature_channels = 16
        self.tissue_bottleneck = nn.Sequential(
            nn.Conv3d(final_channels, tissue_feature_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=tissue_feature_channels),
            nn.SiLU(inplace=True),
        )
        # Refine the coarse HU/component-derived tissue prior with full-resolution
        # projection-conditioned features.  The last layer starts at zero, so V2
        # begins from the stable analytic prior and learns only the missing
        # high-resolution correction to the gate.
        self.gate_refiner = nn.Sequential(
            nn.Conv3d(
                tissue_feature_channels + 1,
                tissue_feature_channels + 1,
                kernel_size=3, padding=1,
                groups=tissue_feature_channels + 1,
                bias=False,
            ),
            nn.Conv3d(tissue_feature_channels + 1, 8, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=8),
            nn.SiLU(inplace=True),
            nn.Conv3d(8, 1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.gate_refiner[-1].weight)
        nn.init.zeros_(self.gate_refiner[-1].bias)
        self.bone_head = TissueDetailHead(
            tissue_feature_channels + 4, hidden_channels=8, dilations=(1, 2)
        )
        self.soft_head = TissueDetailHead(
            tissue_feature_channels + 2, hidden_channels=8, dilations=(1, 1)
        )

    def forward(self, x, lat, sag, components=None, return_aux=False):
        x_f = self.sfe_3D(x)
        lat_f0, lat_f = self.sfe_2D_lat(lat)
        sag_f0, sag_f = self.sfe_2D_sag(sag)
        x_out_3D = self.swinViT3D(x_f.contiguous())
        x_out_lat = self.swinViT2D_lat(lat_f.contiguous())
        x_out_sag = self.swinViT2D_sag(sag_f.contiguous())


        ##################
        # Backprojection #
        ##################

        fuse = self.se_4(torch.cat((x_out_3D[4],
                          self.back_project(x_out_lat[4], x_out_sag[4])), dim=1))
        x_out = self.unsampling4(fuse)

        fuse = self.se_3(torch.cat((x_out_3D[3],
                          self.back_project(x_out_lat[3], x_out_sag[3]), x_out), dim=1))
        x_out = self.unsampling3(fuse)

        fuse = self.se_2(torch.cat((x_out_3D[2],
                          self.back_project(x_out_lat[2], x_out_sag[2]), x_out), dim=1))
        x_out = self.unsampling2(fuse)

        fuse = self.se_1(torch.cat((x_out_3D[1],
                          self.back_project(x_out_lat[1], x_out_sag[1]), x_out), dim=1))
        x_out = self.unsampling1(fuse)

        fuse = self.se_0(torch.cat((x_out_3D[0],
                          self.back_project(x_out_lat[0], x_out_sag[0]), x_out), dim=1))

        if self.decoder_device is not None:
            fuse = fuse.to(self.decoder_device, non_blocking=True)

        x_out = self.decoder1(fuse)

        if self.output_device is not None:
            x_out = x_out.to(self.output_device, non_blocking=True)
            lat_f0 = lat_f0.to(self.output_device, non_blocking=True)
            sag_f0 = sag_f0.to(self.output_device, non_blocking=True)
        x_out = torch.cat((x_out, self.back_project(lat_f0, sag_f0)), dim=1)

        # Global residual base. The dual-tissue heads only predict corrections,
        # so the good LRIG geometry is preserved instead of being regenerated.
        x_base = F.interpolate(
            x, size=x_out.shape[-3:], mode="trilinear", align_corners=False
        ).to(x_out.device)

        tissue_feature = self.tissue_bottleneck(x_out)
        bone_gate, soft_gate, boundary_gate, bone_core = \
            self._make_tissue_guidance(
                x_base, tissue_feature, components=components
        )
        lap = torch.tanh(self._laplacian3d(x_base))

        bone_input = torch.cat(
            (tissue_feature, x_base, bone_gate, boundary_gate, lap), dim=1
        )
        soft_input = torch.cat((tissue_feature, x_base, soft_gate), dim=1)
        bone_delta = self.bone_head(bone_input)
        soft_delta = self.soft_head(soft_input)

        # The dilated bone gate includes the contour neighborhood; the soft
        # gate is complementary in the core but overlaps at the boundary.
        pred = x_base + bone_gate * bone_delta + soft_gate * soft_delta
        if not return_aux:
            return pred
        aux = {
            "x_base": x_base,
            "bone_delta": bone_delta,
            "soft_delta": soft_delta,
            "bone_gate": bone_gate,
            "soft_gate": soft_gate,
            "boundary_gate": boundary_gate,
            "bone_core": bone_core,
        }
        return pred, aux

    @staticmethod
    def _laplacian3d(x):
        """Six-neighbour 3D Laplacian used as an explicit bone-edge cue."""
        kernel = x.new_zeros((1, 1, 3, 3, 3))
        kernel[0, 0, 1, 1, 1] = -6.0
        kernel[0, 0, 0, 1, 1] = 1.0
        kernel[0, 0, 2, 1, 1] = 1.0
        kernel[0, 0, 1, 0, 1] = 1.0
        kernel[0, 0, 1, 2, 1] = 1.0
        kernel[0, 0, 1, 1, 0] = 1.0
        kernel[0, 0, 1, 1, 2] = 1.0
        return F.conv3d(x, kernel, padding=1)

    def _make_tissue_guidance(self, x_base, tissue_feature, components=None):
        """Build a learned full-resolution bone/soft gate.

        The trilinearly enlarged LRIG output and its bone component provide a
        stable HU prior.  A zero-initialized residual refiner then uses the
        projection-conditioned 128^3 feature map to remove the coarse 64^3 gate
        grid.  This also gives the gate an explicit supervised target during
        training instead of treating it as a fixed threshold heuristic.
        """
        threshold = (self.bone_threshold_hu - self.hu_min) / self.hu_range
        temperature = max(self.tissue_temperature_hu / self.hu_range, 1e-4)

        base_core = torch.sigmoid((x_base - threshold) / temperature)
        if components is not None and components[0] is not None:
            bone_component = F.interpolate(
                components[0].detach().to(x_base.device), size=x_base.shape[-3:],
                mode="trilinear", align_corners=False
            )
            component_core = torch.sigmoid((bone_component - threshold) / temperature)
            prior_core = torch.maximum(base_core, component_core)
        else:
            prior_core = base_core

        eps = 1e-4
        prior_logits = torch.logit(prior_core.clamp(eps, 1.0 - eps))
        gate_residual = self.gate_refiner(
            torch.cat((tissue_feature, x_base), dim=1)
        )
        core = torch.sigmoid(prior_logits + gate_residual)

        # A 3-voxel contour band is sufficient at 128^3 and avoids the visibly
        # oversized blocky support produced by the old 5x5x5 dilation.
        bone_gate = F.max_pool3d(core, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool3d(-core, kernel_size=3, stride=1, padding=1)
        boundary_gate = (bone_gate - eroded).clamp_(0.0, 1.0)
        # Boundary overlap is deliberate: soft-tissue alignment and bone edge
        # refinement can both contribute in partial-volume voxels.
        soft_gate = (1.0 - core + 0.15 * boundary_gate).clamp_(0.0, 1.0)
        return bone_gate, soft_gate, boundary_gate, core

    def set_decoder_device(self, device):
        """Place the final 64³ to 128³ upsampling block on a second device."""
        self.decoder_device = torch.device(device)
        self.output_device = next(self.tissue_bottleneck.parameters()).device
        self.decoder1.to(self.decoder_device)
        return self

    def back_project(self, ap_feature, lr_feature):
        """Backproject AP/LR features into the centered [z,y,x] volume."""
        return self.backprojector(ap_feature, lr_feature, output_size=ap_feature.shape[-1])


class SENet(nn.Module):
    def __init__(self, in_channel, reduction_ratio=1):
        super(SENet, self).__init__()
        self.globalAvgPool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Linear(in_features=in_channel, out_features=round(in_channel/reduction_ratio))
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_features=round(in_channel/reduction_ratio), out_features=in_channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.globalAvgPool(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        out = out.view(out.size(0), out.size(1), 1, 1, 1)
        out = out * x
        return out
