"""Calibrated EBSD measurements and grain graph reconstruction."""
from .maps import Scan, from_samples, read
from .segmentation import Reconstruction, segment

__all__ = ['Scan', 'Reconstruction', 'from_samples', 'read', 'segment', 'build_ebsd_graph']


def build_ebsd_graph(scan, config=None, output_options=None, *, include_statistics=False):
    """Build the established EBSDGraphResult from a scan or file path.

    Use segment(scan) for calibrated labels, measurements and plotting.
    """
    from ..graph_workflow import build_ebsd_graph as build
    return build(scan, config, output_options, include_statistics=include_statistics)
