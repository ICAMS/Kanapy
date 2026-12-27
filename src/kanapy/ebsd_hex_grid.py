"""Compatibility alias for kanapy.ebsd.hex_grid."""
import sys
from .ebsd import hex_grid as _implementation

sys.modules[__name__] = _implementation
