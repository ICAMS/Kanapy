"""Compatibility alias for kanapy.voxel.packing."""
import sys
from ..voxel import packing as _implementation

sys.modules[__name__] = _implementation
