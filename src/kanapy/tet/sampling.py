"""Barycentric point location in a lifted tetrahedral partition."""
from itertools import product

import numpy as np
from scipy.spatial import cKDTree


def sample_labels(model, points):
    """Locate physical xyz coordinates, including queries outside a periodic cell.

    Translate the query into the local frame of each relevant whole tetrahedron.
    On a common face, edge or vertex the smallest incident grain ID wins.

    Parameters
    ----------
    model : TetRVE
        Tetrahedral model to query.
    points : array_like
        Point coordinates with xyz in the final dimension.

    Returns
    -------
    ndarray
        Grain labels with the leading shape of the query points.
    """
    shape = np.shape(points)
    if not shape or shape[-1] != 3:
        raise ValueError('Expected points with final dimension 3')
    q = np.asarray(points, float).reshape(-1, 3) - model.domain.origin
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite query coordinates')
    box = model.domain.size
    periodic = model.domain.periodic
    if periodic:
        q %= box
    elif np.any((q < -1e-12*box) | (q > box*(1+1e-12))):
        raise ValueError('Points outside nonperiodic domain')
    if not len(q):
        return np.empty(shape[:-1], dtype=model.grain_ids.dtype)
    tree = cKDTree(q)
    xyz = model.points[model.tets] - model.domain.origin
    inv = np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
    lo, hi = xyz.min(axis=1), xyz.max(axis=1)
    middle = (lo+hi)/2
    radius = np.linalg.norm(hi-lo, axis=1)/2 + 1e-11*box.max()
    offsets = [(0, 0, 0)]
    if periodic:
        low = np.ceil(-hi.max(axis=0)/box-1e-12).astype(int)
        high = np.floor(1-lo.min(axis=0)/box+1e-12).astype(int)
        offsets = product(*(range(i, j+1) for i, j in zip(low, high)))

    result = np.full(len(q), model.grain_ids.max(), dtype=model.grain_ids.dtype)
    hits = np.zeros(len(q), dtype=int)
    interior = np.zeros(len(q), dtype=bool)
    tol = 1e-10
    for offset in offsets:
        shift = box * offset
        active = np.flatnonzero(((lo+shift <= box*(1+tol)) &
                                 (hi+shift >= -tol*box)).all(axis=1))
        if not len(active):
            continue
        candidates = tree.query_ball_point(middle[active]+shift, radius[active])
        cell = np.repeat(active, [len(row) for row in candidates])
        if not len(cell):
            continue
        query = np.concatenate(candidates).astype(int)
        delta = q[query]-shift-xyz[cell, 0]
        bary = np.einsum('ni,nij->nj', delta, inv[cell])
        minimum = np.minimum(bary.min(axis=1), 1-bary.sum(axis=1))
        inside = minimum >= -tol
        np.add.at(hits, query[inside], 1)
        interior[query[minimum > tol]] = True
        np.minimum.at(result, query[inside], model.grain_ids[cell[inside]])
    if np.any((hits > 1) & interior):
        raise ValueError('Overlapping tetrahedra at sample points')
    if np.any(hits == 0):
        raise ValueError(f'{np.sum(hits == 0)} sample points uncovered')
    return result.reshape(shape[:-1])
