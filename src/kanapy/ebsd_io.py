"""Compatibility alias for kanapy.ebsd.io."""
import sys
from .ebsd import io as _implementation

sys.modules[__name__] = _implementation
