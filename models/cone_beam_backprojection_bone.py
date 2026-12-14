from configs import knee_geometry

from .cone_beam_backprojection import ConeBeamBackprojector


class KneeBiplaneConeBeamBackprojector(ConeBeamBackprojector):
    """BONE/KneeBiplane backprojection for volume coordinates ordered as [z,y,x].

    FRT/AP uses a source at +x with detector coordinates (+y,-z). LAT/LR uses
    a source at +y with detector coordinates (-x,-z). The negative z convention
    includes the row flip already applied to the saved projections.
    """

    volume_extent_mm = knee_geometry.VOLUME_EXTENT_MM
    detector_extent_mm = knee_geometry.DETECTOR_EXTENT_MM
    source_axis_distances_mm = knee_geometry.SOURCE_AXIS_DISTANCES_MM
    source_detector_distances_mm = knee_geometry.SOURCE_DETECTOR_DISTANCES_MM

    def _voxel_geometry(self, x, y, z):
        ap_sod, lr_sod = self.source_axis_distances_mm
        yield ap_sod - x, y, -z, (x - ap_sod, y, z)
        yield lr_sod - y, -x, -z, (x, y - lr_sod, z)
