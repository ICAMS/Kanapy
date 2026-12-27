"""Compatibility alias for kanapy.voxel.collisions."""
import sys
from ..voxel import collisions as _implementation

sys.modules[__name__] = _implementation
