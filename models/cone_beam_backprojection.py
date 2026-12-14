import torch
import torch.nn as nn
import torch.nn.functional as F


class ConeBeamBackprojector(nn.Module):
    """Lift detector features [B,C,v,u] to a centered volume [B,C,z,y,x].

    Geometry buffers follow the model device and stay out of checkpoints.
    """

    def __init__(self, volume_sizes):
        super().__init__()
        sizes = sorted({int(size) for size in volume_sizes})
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("volume_sizes must contain positive integers")
        self.volume_sizes = tuple(sizes)
        for size in self.volume_sizes:
            voxel_size = self.volume_extent_mm / size
            coordinates = (torch.arange(size, dtype=torch.float32) + 0.5 - size / 2.0) * voxel_size
            z, y, x = torch.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
            for view, (axial, u, v, ray) in enumerate(self._voxel_geometry(x, y, z)):
                grid, distance_weight, chord_length = self._build_view(size, view, axial, u, v, ray)
                self.register_buffer(f"view{view}_grid_{size}", grid, persistent=False)
                self.register_buffer(f"view{view}_weight_{size}", distance_weight, persistent=False)
                self.register_buffer(f"view{view}_chord_{size}", chord_length, persistent=False)

    def _build_view(self, size, view, axial, u, v, ray):
        scale = self.source_detector_distances_mm[view] / axial
        # With align_corners=False, normalized coordinates are measured from
        # the physical detector center in units of its half extent.
        grid = torch.stack(
            (2.0 * (scale * u) / self.detector_extent_mm,
             2.0 * (scale * v) / self.detector_extent_mm),
            dim=-1,
        )
        distance_weight = (self.source_axis_distances_mm[view] / axial).square()
        # Chord length in voxel units for a ray through the voxel center.
        dx, dy, dz = ray
        ray_length = torch.sqrt(dx * dx + dy * dy + dz * dz)
        dominant = torch.maximum(torch.maximum(dx.abs(), dy.abs()), dz.abs())
        chord_length = ray_length / dominant.clamp(min=1e-9)
        volume_shape = (1, 1, size, size, size)
        return (
            # 2D grid_sample treats z and y as one combined row axis.
            grid.reshape(1, size * size, size, 2),
            distance_weight.reshape(volume_shape),
            chord_length.reshape(volume_shape),
        )

    def _backproject_view(self, feature, size, view):
        grid = getattr(self, f"view{view}_grid_{size}").to(device=feature.device)
        sampled = F.grid_sample(
            feature,
            grid.expand(feature.shape[0], -1, -1, -1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        # Autocast may promote grid_sample to float32. Restore the feature dtype.
        volume = sampled.reshape(feature.shape[0], feature.shape[1], size, size, size)
        volume = volume.to(feature.dtype)
        chord = getattr(self, f"view{view}_chord_{size}").to(volume)
        weight = getattr(self, f"view{view}_weight_{size}").to(volume)
        return volume * chord * weight

    def forward(self, view0_feature, view1_feature, output_size=None):
        if view0_feature.ndim != 4 or view1_feature.ndim != 4:
            raise ValueError("Cone-beam backprojection expects two [B,C,H,W] tensors")
        if view0_feature.shape != view1_feature.shape:
            raise ValueError("The two detector feature shapes must match")
        if view0_feature.shape[-2] != view0_feature.shape[-1]:
            raise ValueError("Square detector features are required")
        size = int(view0_feature.shape[-1] if output_size is None else output_size)
        if size not in self.volume_sizes:
            raise ValueError(f"No cone-beam grid for size {size}; available sizes: {self.volume_sizes}")
        return self._backproject_view(view0_feature, size, 0) + self._backproject_view(view1_feature, size, 1)
