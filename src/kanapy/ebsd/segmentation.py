"""Phase-aware segmentation with a pluggable misorientation service."""
from dataclasses import dataclass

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

    def measure(self, *, plan=None):
        from ..analysis import measure
        return measure(self.labels, plan=plan)


def _donors(scan, min_phase_fraction):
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


def segment(scan, *, misorientation_deg=5., backend='orix', min_phase_fraction=0.):
    """Join side-sharing pixels of the same phase within a local angle threshold.

    Optional small-phase cleanup uses the nearest retained donor and leaves
    unindexed pixels masked. Unlike a full legacy EBSDmap run, this operation
    does not merge isolated small grains or fit descriptor distributions.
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
