"""Boundary variations of grain statistics and geometric regularization."""
import numpy as np


def shape_gradient(mesh, moments, dV, dC, *, points=None):
    """Assemble partials of E(V,C) on linear triangular elements.

    Integrate the quadratic pressure times each shape function exactly via
    the barycentric third moment. For vertices y_j relative to the centroid,
    integral N_i yy^T / area = ((s+y_i)(s+y_i)^T + sum y_j y_j^T
    + y_i y_i^T)/60, where s = sum y_j.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    moments : GrainMoments
        Oriented face incidences and current grain moments.
    dV : ndarray
        Energy derivatives with respect to grain volumes.
    dC : ndarray
        Energy derivatives with respect to grain covariance tensors.
    points : ndarray, optional
        Cartesian node coordinates with shape (n, 3).

    Returns
    -------
    ndarray
        Spatial energy gradient at each mesh node.
    """
    points = mesh.surface.points if points is None else points
    rows, tri = moments.rows, moments.oriented
    xyz = points[tri]
    y = xyz - moments.centroids[rows, None, :]
    a, b, c = xyz.transpose(1, 0, 2)
    area_vector = .5*np.cross(b-a, c-a)
    B = np.asarray(dC) / moments.volumes[:, None, None]
    constant = np.asarray(dV) - np.einsum('nij,nij->n', B, moments.covariances)
    matrix = B[rows]

    def quadratic(z):
        """Evaluate the covariance contribution to boundary pressure.

        Parameters
        ----------
        z : ndarray
            Vertex offsets from the grain centroids.

        Returns
        -------
        ndarray
            Quadratic form of the covariance derivative for each offset.
        """
        return np.einsum('nki,nij,nkj->nk', z, matrix, z)

    q = quadratic(y)
    pressure = (constant[rows, None]/3 +
                (quadratic(y + y.sum(axis=1, keepdims=True))
                 + q + q.sum(axis=1, keepdims=True))/60)
    gradient = np.zeros_like(points)
    np.add.at(gradient, tri, pressure[:, :, None]*area_vector[:, None, :])
    return gradient


def mesh_penalties(mesh, points, shape, junction, quality_target=.55, length_target=.2):
    """Half mean squared relative deficits on all triangles and junction edges.

    length_target is expressed as a fraction of mean cell spacing h.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    points : ndarray
        Cartesian node coordinates with shape (n, 3).
    shape : float
        Strength of the triangle quality penalty.
    junction : float
        Strength of the short junction penalty.
    quality_target : float, optional
        Target dimensionless triangle quality.
    length_target : float, optional
        Minimum target junction length relative to mean grain spacing.

    Returns
    -------
    tuple
        Penalty components and accumulated nodal gradient.
    """
    tri = mesh.surface.triangles
    xyz = points[tri]
    u, v = xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]
    cross = np.cross(u, v)
    area2 = np.linalg.norm(cross, axis=1)
    denom = np.sum(u*u + v*v + (u-v)**2, axis=1)
    scale = 2*np.sqrt(3.)/denom
    quality = scale*area2
    residual = np.maximum(0., 1-quality/quality_target)
    normal = cross/area2[:, None]
    factor = -shape*residual[:, None]/(quality_target*len(tri))
    du = factor*(scale[:, None]*np.cross(v, normal)
                 - (quality/denom)[:, None]*(4*u-2*v))
    dv = factor*(scale[:, None]*np.cross(normal, u)
                 - (quality/denom)[:, None]*(4*v-2*u))
    grad = np.zeros_like(points)
    np.add.at(grad, tri[:, 0], -du-dv)
    np.add.at(grad, tri[:, 1], du)
    np.add.at(grad, tri[:, 2], dv)
    parts = dict(shape=float(.5*shape*np.mean(residual**2)), junction=0.)
    edges = mesh.boundary.junction_edges
    if len(edges):
        h = np.cbrt(np.prod(mesh.box_size)/len(mesh.grain_ids))
        target = length_target*h
        a, b = edges.T
        delta = points[a]-points[b]
        dist = np.linalg.norm(delta, axis=1)
        gap = np.maximum(0., 1-dist/target)
        force = -junction*gap[:, None]*delta/(len(edges)*target*dist[:, None])
        np.add.at(grad, a, force)
        np.add.at(grad, b, -force)
        parts['junction'] = float(.5*junction*np.mean(gap**2))
    return parts, grad


def edge_groups(mesh, ids):
    """Return interior rows and rows with a finite box-edge segment.

    The latter are grouped by the free axis parallel to the box edge.
    Exclude corner and spanning grains.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    ids : array_like
        Grain identifiers in the order of the associated data.

    Returns
    -------
    tuple
        Interior grain rows and groups of rows sharing box edges.
    """
    lookup = {gid: i for i, gid in enumerate(ids)}
    walls = np.zeros((len(ids), 6), bool)
    s = mesh.surface
    tol = 1.e-10*mesh.box_size.max()
    on_wall = np.column_stack((np.abs(s.points) < tol, np.abs(s.points-mesh.box_size) < tol))
    exterior = np.flatnonzero(s.boundary_ids)
    rows = np.array([lookup[s.face_grains[i][0]] for i in exterior], dtype=int)
    walls[rows, s.boundary_ids[exterior]-1] = True
    # An exterior triangle lies on one wall. At least two of its vertices
    # must share a second wall for the grain to own a box-edge segment.
    shared = on_wall[s.triangles[exterior]].sum(axis=1) >= 2
    hits = np.zeros(len(ids), bool)
    hits[rows[shared.sum(axis=1) >= 2]] = True
    touched = walls.reshape(-1, 3, 2).any(axis=2)
    eligible = hits & (walls.sum(axis=1) == 2) & (touched.sum(axis=1) == 2)
    groups = [[] for _ in range(3)]
    for i in np.flatnonzero(eligible):
        axis = int(np.flatnonzero(~touched[i])[0])
        groups[axis].append(i)
    return np.flatnonzero(~touched.any(axis=1)), tuple(np.asarray(g, int) for g in groups)


def edge_shape_energy(covariances, groups, weight):
    """Match mean log aspect and axial variance share to interior means.

    Each represented edge direction contributes equally. The directional
    statistic C_aa / trace(C) remains smooth even for equiaxed grains.
    Derivatives include the change of the interior reference population.

    Parameters
    ----------
    covariances : ndarray
        Spatial covariance matrices with shape (n, 3, 3).
    groups : tuple
        Interior and edge groups from edge_groups.
    weight : float
        Strength of the shape balancing term.

    Returns
    -------
    tuple
        Shape mismatch energy and covariance derivatives.
    """
    interior, edges = groups
    grad = np.zeros_like(covariances, dtype=float)
    active = sum(bool(len(g)) for g in edges)
    if not active or not len(interior) or not weight:
        return 0., grad
    scale = weight/active
    trace = np.trace(covariances, axis1=1, axis2=2)
    values, vectors = np.linalg.eigh(covariances)
    log_ratio = .5*np.log(values[:, 2]/values[:, 0])
    dr = np.zeros(len(trace))
    energy = 0.
    for axis, rows in enumerate(edges):
        if not len(rows):
            continue
        fraction = covariances[:, axis, axis]/trace
        delta = fraction[rows].mean()-fraction[interior].mean()
        gap = log_ratio[rows].mean()-log_ratio[interior].mean()
        energy += .5*scale*(delta**2 + gap**2)
        for group, sign in ((rows, 1.), (interior, -1.)):
            coeff = sign*scale/len(group)
            dr[group] += coeff*gap
            factor = coeff*delta/trace[group]
            grad[group] -= (factor*fraction[group])[:, None, None]*np.eye(3)
            grad[group, axis, axis] += factor
    for j, sign in ((0, -1), (2, 1)):
        mask = np.isclose(values, values[:, j, None], rtol=1e-12, atol=0)
        factor = sign*.5*dr/(values[:, j]*mask.sum(axis=1))
        grad += np.einsum('nij,nkj,nj->nik', vectors, vectors, mask*factor[:, None])
    return float(energy), grad
