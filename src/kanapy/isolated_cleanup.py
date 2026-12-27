"""Compatibility alias for kanapy.ebsd.isolated_cleanup."""
import sys
from .ebsd import isolated_cleanup as _implementation

sys.modules[__name__] = _implementation
