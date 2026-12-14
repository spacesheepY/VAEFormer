from configs import lidc_geometry

from .cone_beam_backprojection import ConeBeamBackprojector


class LIDCConeBeamBackprojector(ConeBeamBackprojector):
    """LIDC AP/LR backprojection for volume coordinates ordered as [z,y,x].

    AP uses a source at -y with detector coordinates (+x,+z). LR uses a
    source at +x with detector coordinates (+y,+z).
    """

    volume_extent_mm = lidc_geometry.VOLUME_EXTENT_MM
    detector_extent_mm = lidc_geometry.DETECTOR_EXTENT_MM
    source_axis_distances_mm = lidc_geometry.SOURCE_AXIS_DISTANCES_MM
    source_detector_distances_mm = lidc_geometry.SOURCE_DETECTOR_DISTANCES_MM

    def _voxel_geometry(self, x, y, z):
        ap_sod, lr_sod = self.source_axis_distances_mm
        yield ap_sod + y, x, z, (x, y + ap_sod, z)
        yield lr_sod - x, y, z, (x - lr_sod, y, z)
