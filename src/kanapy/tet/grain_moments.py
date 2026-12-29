"""Exact moments of a closed, consistently oriented grain triangulation."""
from dataclasses import dataclass

import numpy as np


@dataclass
class GrainMoments:
    """Rows correspond to sorted IDs. Incidence uses zero-based row indices."""
    ids: np.ndarray
    volumes: np.ndarray
    centroids: np.ndarray
    covariances: np.ndarray
    rows: np.ndarray
    oriented: np.ndarray


def _incidence(mesh):
    """Index the outward triangles of each closed grain.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    tuple
        Grain identifiers, grain row per incidence and outward-oriented triangles.
    """
    ids = np.sort(mesh.grain_ids)
    lookup = {g: i for i, g in enumerate(ids)}
    tri = mesh.surface.triangles
    pairs = mesh.surface.face_grains
    internal = np.array([b is not None for a, b in pairs])
    rows = np.array([lookup[a] for a, b in pairs] +
                    [lookup[b] for a, b in pairs if b is not None])
    images = getattr(mesh, "periodic", None)
    other = images.opposite if images is not None else tri[internal, ::-1]
    oriented = np.concatenate((tri, other))
    return ids, rows, oriented


def grain_moments(mesh, *, points=None, incidence=None):
    """Integrate signed tetrahedra about box midpoint, including exterior faces.

    Optional trial points and cached incidence support fixed-connectivity descent.
    'centers' in the Voronoi mesh are seeds, not instantaneous centroids.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    points : ndarray, optional
        Cartesian node coordinates with shape (n, 3).
    incidence : tuple, optional
        Precomputed grain IDs, row mapping and oriented triangle indices.

    Returns
    -------
    GrainMoments
        Volume, centroid, covariance and oriented triangles for each grain.
    """
    ids, rows, oriented = _incidence(mesh) if incidence is None else incidence
    origin = mesh.box_size * .5
    xyz = (mesh.surface.points if points is None else points)[oriented] - origin
    a, b, c = xyz.transpose(1, 0, 2)
    v = np.einsum('ij,ij->i', a, np.cross(b, c))/6
    volume = np.bincount(rows, weights=v, minlength=len(ids))
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError('Nonpositive or nonfinite signed grain volume')
    s = xyz.sum(axis=1)
    first = np.zeros((len(ids), 3))
    second = np.zeros((len(ids), 3, 3))
    np.add.at(first, rows, s * (v/4)[:, None])
    q = np.einsum('nki,nkj->nij', xyz, xyz) + s[:, :, None]*s[:, None, :]
    np.add.at(second, rows, q * (v/20)[:, None, None])
    center = first/volume[:, None]
    cov = second/volume[:, None, None] - center[:, :, None]*center[:, None, :]
    return GrainMoments(ids, volume, center+origin, cov, rows, oriented)
