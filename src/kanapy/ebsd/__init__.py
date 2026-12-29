"""Calibrated EBSD measurements and grain graph reconstruction."""
from .maps import Scan, from_samples, read
from .segmentation import Reconstruction, segment

__all__ = ['Scan', 'Reconstruction', 'from_samples', 'read', 'segment', 'build_ebsd_graph']


def build_ebsd_graph(scan, config=None, output_options=None, *, include_statistics=False):
    """Build the established EBSDGraphResult from a scan or file path.

    Use segment(scan) for calibrated labels, measurements and plotting.

    Parameters
    ----------
    scan : Scan or str or pathlib.Path
        Loaded measurements or path to the EBSD file.
    config : EBSDGraphConfig, optional
        Phase selection, segmentation and grain cleanup settings.
    output_options : EBSDGraphOutputOptions, optional
        Output directory and files to write.
    include_statistics : bool, optional
        Fit geometric distributions for retained phases.

    Returns
    -------
    EBSDGraphResult
        Selected phase, full grain graph and originating analysis.
    """
    from ..graph_workflow import build_ebsd_graph as build
    return build(scan, config, output_options, include_statistics=include_statistics)
