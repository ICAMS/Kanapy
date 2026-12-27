"""Compatibility alias for kanapy.ebsd.multiphase_graph."""
import sys
from .ebsd import multiphase_graph as _implementation

sys.modules[__name__] = _implementation
