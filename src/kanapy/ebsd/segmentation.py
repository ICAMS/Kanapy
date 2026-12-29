"""Phase-aware segmentation with a pluggable misorientation service."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .._contracts import LabelMap2D
from .._crystal import get_backend
from .maps import Scan


@dataclass
class Reconstruction:
    """Pixel labels and donor measurements. Original scan remains unchanged."""
    labels: LabelMap2D
    scan: Scan
    source_indices: np.ndarray
    graph_result: object = None

    @property
    def graph(self):
        """Cleaned NetworkX graph across all retained phases, or None for local.

        Returns
        -------
        networkx.Graph or None
            All retained grains and their contacts, or None for local segmentation.
        """
        return None if self.graph_result is None else self.graph_result.full_graph

    def _analysis(self):
        """Require a graph-backed reconstruction for legacy plotting.

        Returns
        -------
        EBSDmap
            Analysis attached to the graph result.
        """
        if self.graph_result is None:
            raise ValueError('Plotting requires graph reconstruction from ebsd.read()')
        return self.graph_result.ebsd

    def plot_histograms(self, iphase=None):
        """Plot legacy hull-based diameter, aspect and tilt fits by retained phase index.

        Parameters
        ----------
        iphase : int, optional
            Position in the list of retained phases.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().plot_histograms(iphase=iphase)

    def plot_mo_map(self):
        """Plot the orientation angle relative to the reference for each phase.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().plot_mo_map()

    def plot_ipf_map(self, iphase=None):
        """Plot IPF colours of all retained phases or one phase by position.

        Parameters
        ----------
        iphase : int, optional
            Position in the list of retained phases.

        Returns
        -------
        tuple
            Matplotlib figure and axes containing the plot.
        """
        return self._analysis().plot_ipf_map(iphase=iphase)

    def plot_segmentation(self, show_mo=True, show_ipf=True):
        """Overlay the cleaned grain boundaries on the selected maps.

        Parameters
        ----------
        show_mo : bool, optional
            Draw boundaries over the orientation angle map.
        show_ipf : bool, optional
            Draw boundaries over the IPF colour map.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().plot_segmentation(show_mo=show_mo, show_ipf=show_ipf)

    def plot_pf(self, vector=None):
        """Plot pole figures for the retained phases.

        Parameters
        ----------
        vector : array_like, optional
            Three components of the pole direction.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().plot_pf(vector=vector)

    def plot_ipf_key(self):
        """Show the crystallographic IPF colour keys.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().showIPF()

    showIPF = plot_ipf_key

    def plot_graph(self):
        """Plot the NetworkX graph for each phase.

        Returns
        -------
        None
            Draws the plot without returning a figure handle.
        """
        return self._analysis().plot_graph()

    def plot_graph_overlay(self, iphase=None, **kwargs):
        """Overlay grain adjacency on the IPF map.

        Parameters
        ----------
        iphase : int, optional
            Position in the list of retained phases.
        **kwargs : object
            Overlay settings including marker_size, show_ids, save_path and show.

        Returns
        -------
        tuple
            Matplotlib figure and axes containing the plot.
        """
        return self._analysis().plot_graph_overlay(iphase=iphase, **kwargs)

    def measure(self, *, plan=None):
        """Measure reconstructed profiles under the specified sampling plan.

        Parameters
        ----------
        plan : Plan2D, optional
            Window, censoring, minimum profile size and pair statistics.

        Returns
        -------
        Report
            Profile geometry, contacts and selection for the reconstructed map.
        """
        from ..analysis import measure
        return measure(self.labels, plan=plan)


def _donors(scan, min_phase_fraction):
    """Find retained donor measurements for omitted phase pixels.

    Parameters
    ----------
    scan : Scan
        Calibrated measurements returned by the EBSD reader.
    min_phase_fraction : float
        Minimum measured pixel fraction required to retain a phase.

    Returns
    -------
    ndarray
        Measurement index for each raster position after phase reassignment.
    """
    from .phase_assignment import nearest_phase_sources

    field = scan.orientations
    ids, counts = np.unique(field.phase_ids[field.valid], return_counts=True)
    retained = ids[counts >= min_phase_fraction*field.phase_ids.size]
    keep = field.valid & np.isin(field.phase_ids, retained)
    donors = scan.source_indices.copy()
    skipped = (field.valid & ~keep)[donors]
    if skipped.any():
        if not keep.any():
            raise ValueError('No phase survives the phase fraction threshold')
        query = scan.origin[:2]+np.argwhere(skipped)*scan.spacing+.5*scan.spacing
        donors[skipped] = nearest_phase_sources(scan.xy, field.phase_ids,
                                                 np.flatnonzero(keep), query)
    return donors


def segment(scan, *, misorientation_deg=None, backend='orix', min_phase_fraction=None,
            method='auto', config=None):
    """Reconstruct grains and return calibrated labels and plotting methods.

    File scans use the cleaned build_ebsd_graph workflow with its defaults
    (5 degrees and 3% phase fraction). Pass an EBSDGraphConfig to change
    cleanup rules. Explicit angle and fraction override those in config.
    The graph uses the original loaded measurements, including confidence.

    method='local' retains the local connected components algorithm with
    a default minimum phase fraction of zero. It is selected automatically
    for from_samples or a custom crystal backend. It has no graph plots.

    Parameters
    ----------
    scan : Scan
        Calibrated measurements returned by the EBSD reader.
    misorientation_deg : float, optional
        Maximum neighbour misorientation in degrees for local segmentation.
    backend : str or CrystalBackend, optional
        Crystallographic service instance or the orix backend name.
    min_phase_fraction : float, optional
        Minimum measured pixel fraction required to retain a phase.
    method : str, optional
        Reconstruction strategy, auto, graph or local.
    config : EBSDGraphConfig, optional
        Phase selection, segmentation and grain cleanup settings.

    Returns
    -------
    Reconstruction
        Calibrated labels, source indices and graph result when available.
    """
    if method not in ('auto', 'graph', 'local'):
        raise ValueError("Expected method='auto', 'graph' or 'local'")
    if method == 'auto':
        method = 'graph' if scan._loaded is not None and backend == 'orix' else 'local'
    if method == 'local':
        if config is not None:
            raise ValueError('Graph configuration requires graph reconstruction')
        return _local(scan, 5. if misorientation_deg is None else misorientation_deg,
                      backend, 0. if min_phase_fraction is None else min_phase_fraction)
    if backend != 'orix' or scan._loaded is None:
        raise ValueError('Graph reconstruction requires orix and a scan from ebsd.read()')

    from ..graph_workflow import EBSDGraphConfig, build_ebsd_graph
    config = EBSDGraphConfig() if config is None else config
    if misorientation_deg is not None:
        config = replace(config, max_misorientation_degrees=misorientation_deg)
    if min_phase_fraction is not None:
        config = replace(config, min_phase_pixel_fraction=min_phase_fraction)
    if not (0 <= config.max_misorientation_degrees <= 180 and
            0 <= config.min_phase_pixel_fraction <= 1):
        raise ValueError('Expected an angle in [0,180] and a phase fraction in [0,1]')
    result = build_ebsd_graph(scan, config=config, include_statistics=True)
    return _from_graph(scan, result)


def _from_graph(scan, result):
    """Map the final legacy pixel ownership to increasing specimen x and y.

    Parameters
    ----------
    scan : Scan
        Calibrated measurements returned by the EBSD reader.
    result : EBSDGraphResult
        Completed graph analysis including all retained phases.

    Returns
    -------
    Reconstruction
        Labels in specimen coordinates with the original graph attached.
    """
    graph = result.full_graph
    ebsd = result.ebsd
    source = graph.graph['label_map']
    if ebsd.hex_grid:
        # Legacy resampling creates a row-major y,x grid. Its default
        # spacing can differ from the equal-area grid of the raw Scan.
        indices = np.arange(source.size).reshape(source.shape).T
        spacing = np.array([ebsd.dx, ebsd.dy])
        origin = np.r_[ebsd.grid_origin_x, ebsd.grid_origin_y, 0.]
        origin[:2] -= .5*spacing
    else:
        indices = scan.source_indices
        spacing, origin = scan.spacing, scan.origin
    labels = source.ravel()[indices]
    # Absorption across a phase boundary changes ownership. Derive the
    # final phase from the surviving node, not the original measurement.
    phase = np.zeros(int(labels.max())+1, dtype=int)
    for node, attrs in graph.nodes(data=True):
        phase[node] = attrs['phase_id']
    image = LabelMap2D(labels, phase[labels], labels > 0, spacing, origin, unit=scan.unit)
    return Reconstruction(image, scan, ebsd._analysis_source_indices[indices], result)


def _local(scan, misorientation_deg, backend, min_phase_fraction):
    """Join adjacent pixels by phase and local misorientation.

    Parameters
    ----------
    scan : Scan
        Calibrated measurements returned by the EBSD reader.
    misorientation_deg : float
        Maximum neighbour misorientation in degrees for local segmentation.
    backend : str or CrystalBackend
        Crystallographic service instance or the orix backend name.
    min_phase_fraction : float
        Minimum measured pixel fraction required to retain a phase.

    Returns
    -------
    Reconstruction
        Side-connected labels and donor indices without graph cleanup.
    """
    if not 0 <= misorientation_deg <= 180 or not 0 <= min_phase_fraction <= 1:
        raise ValueError('Expected an angle in [0,180] and a phase fraction in [0,1]')
    service = get_backend(backend)
    field = scan.orientations
    donors = _donors(scan, min_phase_fraction)
    valid = field.valid[donors]
    phase = field.phase_ids[donors]
    pixel = np.arange(phase.size).reshape(phase.shape)
    src = np.r_[pixel[:-1].ravel(), pixel[:, :-1].ravel()]
    dst = np.r_[pixel[1:].ravel(), pixel[:, 1:].ravel()]
    same = (valid.flat[src] & valid.flat[dst] & (phase.flat[src] == phase.flat[dst]))
    src, dst = src[same], dst[same]
    join = np.zeros(len(src), bool)
    for pid in np.unique(phase.flat[src]):
        edges = np.flatnonzero(phase.flat[src] == pid)
        for start in range(0, len(edges), 16384):
            batch = edges[start:start+16384]
            angles = np.asarray(service.misorientation(
                field.quaternions[donors.flat[src[batch]]],
                field.quaternions[donors.flat[dst[batch]]], field.symmetries[pid]))
            if angles.shape != batch.shape or not np.isfinite(angles).all():
                raise ValueError('Invalid misorientation array from crystal backend')
            join[batch] = angles <= np.deg2rad(misorientation_deg)
    graph = coo_matrix((np.ones(join.sum(), bool), (src[join], dst[join])),
                       shape=(phase.size, phase.size))
    _, components = connected_components(graph, directed=False)
    labels = np.zeros_like(pixel)
    labels[valid] = np.unique(components[valid.ravel()], return_inverse=True)[1]+1
    image = LabelMap2D(labels, np.where(valid, phase, 0), valid, scan.spacing,
                       scan.origin, unit=scan.unit)
    return Reconstruction(image, scan, donors)
