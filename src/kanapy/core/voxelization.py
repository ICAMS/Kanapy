"""Compatibility alias for kanapy.voxel.voxelization."""
import sys
from ..voxel import voxelization as _implementation

sys.modules[__name__] = _implementation
