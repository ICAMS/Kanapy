"""Compatibility alias for kanapy.ebsd.multiphase_plot."""
import sys
from .ebsd import multiphase_plot as _implementation

sys.modules[__name__] = _implementation
