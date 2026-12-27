"""Compatibility alias for kanapy.voxel.voxelization_legacy."""
import sys
from ..voxel import voxelization_legacy as _implementation

sys.modules[__name__] = _implementation
