"""Canonical LIDC-IDRI two-view cone-beam geometry and normalization.

These constants match ``DATA/DATA_FROM_BG/LIDC-IDRI/utilis/reconstructor.py``
and the generator used for ``proj_64_new``/``proj_128_new``.
"""

import math


# The 64^3 and 128^3 tensors represent the same centered 300 mm chest FOV.
VOLUME_EXTENT_MM = 300.0

# Geo uses a 128 x 128 detector with 4.6875 mm pixels. Downsampled detector
# feature maps retain the same 600 mm physical FOV.
DETECTOR_EXTENT_MM = 600.0

# Saved [2, H, W] order. This is TIGRE [-pi/2, 0], matching Geo.angles.
VIEW_NAMES = ("AP", "LR")
VIEW_ANGLES_RAD = (-math.pi / 2.0, 0.0)
SOURCE_AXIS_DISTANCES_MM = (575.0, 575.0)  # DSO/SOD
SOURCE_DETECTOR_DISTANCES_MM = (1050.0, 1050.0)  # DSD/SDD

# LIDC preprocessing and projection generation map this HU interval to [0, 1].
CT_HU_MIN = -1024.0
CT_HU_MAX = 2000.0

# ``new/noisy`` stores physical noisy line integrals directly. ``noisy_norm``
# would instead use p / 8, but it is intentionally not used by this project.
PROJECTION_SCALE = 1.0
