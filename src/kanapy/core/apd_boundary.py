"""Compatibility alias for kanapy._geometry.apd_boundary."""
import sys
from .._geometry import apd_boundary as _implementation

sys.modules[__name__] = _implementation
