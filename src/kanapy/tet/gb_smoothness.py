"""Smooth individual GB patches while retaining sharp physical junctions."""
import numpy as np


def face_neighbors(mesh):
    """Pairs of triangles sharing an edge within one internal source polygon.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    ndarray
        Pairs of adjacent triangle indices for the bending penalty.
    """
    s = mesh.surface
    edges = {}
    pairs = []
    for i in np.flatnonzero(s.boundary_ids == 0):
        a, b, c = s.triangles[i]
        for x, y in ((a, b), (b, c), (c, a)):
            key = (s.source_faces[i], min(x, y), max(x, y))
            if key in edges:
                pairs.append((edges[key], i))
            else:
                edges[key] = i
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def bending_energy(mesh, points, pairs, bending):
    """Return weighted mean 1-cos(dihedral normal angle) and nodal gradient.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    points : ndarray
        Cartesian node coordinates with shape (n, 3).
    pairs : ndarray
        Neighbouring triangle index pairs.
    bending : float
        Weight of the neighbouring triangle bending penalty.

    Returns
    -------
    tuple
        Bending energy and its derivative at each vertex.
    """
    if not np.isfinite(bending) or bending < 0:
        raise ValueError('bending must be finite and nonnegative')
    grad = np.zeros_like(points, dtype=float)
    if not bending or not len(pairs):
        return 0., grad
    tri = mesh.surface.triangles
    a, b, c = points[tri].transpose(1, 0, 2)
    u, v = b-a, c-a
    cross = np.cross(u, v)
    lengths = np.linalg.norm(cross, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError('Degenerate surface triangle')
    normals = cross/lengths
    left, right = pairs.T
    gap = normals[left]-normals[right]
    scale = bending/len(pairs)
    dn = np.zeros_like(normals)
    np.add.at(dn, left, scale*gap)
    np.add.at(dn, right, -scale*gap)
    dcross = (dn - normals*(dn*normals).sum(axis=1, keepdims=True))/lengths
    du, dv = np.cross(v, dcross), np.cross(dcross, u)
    np.add.at(grad, tri[:, 0], -du-dv)
    np.add.at(grad, tri[:, 1], du)
    np.add.at(grad, tri[:, 2], dv)
    return float(.5*scale*np.sum(gap**2)), grad
