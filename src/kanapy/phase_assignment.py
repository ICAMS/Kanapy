"""Compatibility alias for kanapy.ebsd.phase_assignment."""
import sys
from .ebsd import phase_assignment as _implementation

sys.modules[__name__] = _implementation
