"""Canonical KneeBiplane acquisition and preprocessing constants.

The geometry below was verified against all 758 ``transforms.json`` files in
``DATA_FROM_BG/KneeBiplane/{train,test}`` on 2026-07-31.  Every case has the
same centered relative geometry; only the absolute patient-space isocenter
changes between cases.
"""

# Network volumes are [B, C, z, y, x].  The original 256^3 CT has 0.8 mm
# isotropic spacing, so every preprocessed resolution keeps a 204.8 mm FOV.
VOLUME_EXTENT_MM = 204.8

# Original detector: 256 x 256 pixels at 1.016 mm.  Resized detector tensors
# keep the same physical FOV at every feature-map resolution.
DETECTOR_EXTENT_MM = 260.096

# View order in every saved [2, H, W] projection tensor.
VIEW_NAMES = ("FRT/AP", "LAT/LR")
SOURCE_AXIS_DISTANCES_MM = (987.0, 918.0)  # SAD/DSO
SOURCE_DETECTOR_DISTANCES_MM = (1300.0, 1300.0)  # SID/DSD

# preprocess_knee_biplane.py defaults used to create preprocessed_64_128.
CT_HU_MIN = -1000.0
CT_HU_MAX = 2000.0
PROJECTION_SCALE = 3000.0

