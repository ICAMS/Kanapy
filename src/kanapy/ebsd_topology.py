"""Compatibility alias for kanapy.analysis.topology."""
import sys
from .analysis import topology as _implementation

sys.modules[__name__] = _implementation
