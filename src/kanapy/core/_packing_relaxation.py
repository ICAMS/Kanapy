"""Compatibility alias for kanapy.voxel._packing_relaxation."""
import sys
from ..voxel import _packing_relaxation as _implementation

sys.modules[__name__] = _implementation
