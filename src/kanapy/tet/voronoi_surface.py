"""Center-only, box-clipped Voronoi grain surfaces (no voxels or volume tets)."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, cKDTree

from .._geometry.apd_boundary import APDBoundaryComplex, APDBoundaryTriangles, extract_boundary_complex


@dataclass
class VoronoiSurfaceMesh:
    """Shared surface and its polygon/junction topology.

    ``surface`` includes exterior triangles, closing every grain. Its original
    point indices coincide with ``boundary``; polygon centroids are appended.
    ``boundary.junction_edges`` and ``junction_curves`` identify lines with at
    least three incident grains, including higher-order lines. Each curve has
    ordered vertex IDs and a grain tuple. ``vertex_grains`` records incidence
    at every polygon vertex; ``higher_order_vertices`` selects >=4 grains.
    Box contacts are in ``boundary.boundary_junction_vertices``. Boundary IDs
    are 1/2=x min/max, 3/4=y min/max, 5/6=z min/max; zero means internal.
    """
    centers: np.ndarray
    box_size: np.ndarray
    grain_ids: np.ndarray
    boundary: APDBoundaryComplex
    surface: APDBoundaryTriangles
    periodic: object = None

    @property
    def higher_order_vertices(self):
        """Locate higher-order point junctions.

        Returns
        -------
        ndarray
            Boundary vertex indices incident to at least four grains.
        """
        return np.array([v for v, grains in self.boundary.vertex_grains.items()
                         if len(grains) >= 4], dtype=int)


def build_voronoi_surface(centers, box_size, grain_ids=None, *, tolerance=1e-9,
                          allow_exterior_sites=False, metric=None):
    """Triangulate a Voronoi partition inside [0, box_size].

    A common positive definite metric may replace Euclidean distance.
    The construction uses no grain-specific metrics, APD weights,
    voxel assignments or background mesh. All centers must be distinct and
    inside the closed nonperiodic box unless allow_exterior_sites is set.
    Exterior sites retain their true bisectors and must still own a resolved
    cell inside the box. Grain IDs default to 1..N.
    Halfspace intersections are computed per grain; this is intended for small
    experiments, not yet large assemblies. Coordinates are normalized by the
    largest box dimension; tolerance controls vertex welding and face detection.
    Features at that scale are not resolved and may raise a shell-validity error.

    Parameters
    ----------
    centers : ndarray
        Grain centres with three coordinates per site.
    box_size : array_like
        Physical box lengths along x, y and z.
    grain_ids : array_like, optional
        Grain identifiers in the order of the associated data.
    tolerance : float, optional
        Geometric tolerance for resolving coincident features.
    allow_exterior_sites : bool, optional
        Permit sites outside the box if their clipped cells remain resolved.
    metric : ndarray, optional
        Common symmetric positive definite quadratic distance metric.

    Returns
    -------
    VoronoiSurfaceMesh
        Clipped cells, shared interfaces and triangulated grain boundaries.
    """
    centers = np.asarray(centers, dtype=float)
    box = np.asarray(box_size, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != 3 or not len(centers)
            or not np.isfinite(centers).all()):
        raise ValueError('centers must be a nonempty finite (N, 3) array')
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError('box_size must contain three positive finite lengths')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be positive and finite')
    if not allow_exterior_sites and (np.any(centers < 0) or np.any(centers > box)):
        raise ValueError('centers must lie inside the box')
    if metric is not None:
        metric = np.asarray(metric, float)
        if (metric.shape != (3, 3) or not np.isfinite(metric).all()
                or not np.allclose(metric, metric.T) or np.linalg.eigvalsh(metric).min() <= 0):
            raise ValueError('Expected a symmetric positive definite Voronoi metric')
    n = len(centers)
    ids = np.arange(1, n+1) if grain_ids is None else np.asarray(grain_ids)
    if (ids.shape != (n,) or ids.dtype.kind not in 'iu'
            or len(np.unique(ids)) != n):
        raise ValueError('grain_ids must be distinct integers, one per center')
    scale = box.max()
    seeds, lengths = centers/scale, box/scale
    if n > 1 and cKDTree(seeds).query_pairs(10*tolerance):
        raise ValueError('centers are duplicate or closer than the tolerance')
    box_normals = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]])
    box_offsets = np.array([0,-lengths[0],0,-lengths[1],0,-lengths[2]])
    local_cells = []
    all_points = []
    for i, seed in enumerate(seeds):
        others = np.delete(seeds, i, axis=0)
        normals = others-seed
        if metric is not None:
            normals = normals @ metric
        norms = np.linalg.norm(normals, axis=1)
        offsets = -np.sum(normals*(others+seed), axis=1)/2
        normals = np.vstack((box_normals, normals/norms[:, None]))
        offsets = np.r_[box_offsets, offsets/norms]
        # A strict interior point is needed even for seeds on the box boundary.
        fit = linprog([0,0,0,-1], A_ub=np.c_[normals, np.ones(len(normals))],
                      b_ub=-offsets, bounds=[(None,None)]*4, method='highs')
        if not fit.success or fit.x[3] <= tolerance:
            raise ValueError(f'Grain {ids[i]} is unresolved at this tolerance')
        points = HalfspaceIntersection(np.c_[normals, offsets], fit.x[:3]).intersections
        start = len(all_points)
        all_points.extend(points)
        local_cells.append((points, start, normals, offsets))
    # Weld across cells, including degenerate Voronoi vertices (>4 grains).
    xyz = np.asarray(all_points)
    parent = np.arange(len(xyz))
    def root(a):
        """Find the canonical index of a coincident vertex.

        Parameters
        ----------
        a : int
            Vertex index in the disjoint-set forest.

        Returns
        -------
        int
            Representative of the welded vertex class.

        Notes
        -----
        Compresses the visited paths in the parent array.
        """
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in sorted(cKDTree(xyz).query_pairs(tolerance)):
        parent[root(b)] = root(a)
    groups = {}
    for a in range(len(xyz)):
        groups.setdefault(root(a), []).append(a)
    mapping = np.empty(len(xyz), dtype=int)
    welded = []
    for indices in groups.values():
        mapping[indices] = len(welded)
        welded.append(xyz[indices].mean(axis=0))
    welded = np.asarray(welded)
    faces, regions, boundaries, lookup = [], [], [], {}
    for i, (points, start, normals, offsets) in enumerate(local_cells):
        # Skip distant bisectors in one vectorized pass for large RVEs.
        close = ((np.abs(normals @ points.T + offsets[:, None]) <= tolerance)
                 .sum(axis=1) >= 3)
        for plane in np.flatnonzero(close):
            normal, offset = normals[plane], offsets[plane]
            active = np.flatnonzero(np.abs(points @ normal+offset) <= tolerance)
            vertices = np.unique(mapping[start+active])
            if len(vertices) < 3:
                continue
            key = tuple(vertices)
            if key in lookup:
                fi = lookup[key]
                if regions[fi][1] != -1 or boundaries[fi]:
                    raise ValueError('Ambiguous face incidence at this tolerance')
                regions[fi][1] = i
                continue
            coords = welded[vertices]
            axis = np.eye(3)[np.argmin(np.abs(normal))]
            u = np.cross(normal, axis)
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            delta = coords-coords.mean(axis=0)
            order = np.argsort(np.arctan2(delta @ v, delta @ u))
            lookup[key] = len(faces)
            faces.append(vertices[order])
            regions.append([i, -1])
            boundaries.append(plane+1 if plane < 6 else 0)
    regions = np.asarray(regions)
    boundaries = np.asarray(boundaries, dtype=np.int8)
    if np.any((regions[:,1] == -1) & (boundaries == 0)):
        raise ValueError('Unmatched internal face; reduce tolerance or check centers')
    partition = SimpleNamespace(points=np.asarray(welded)*scale, faces=tuple(faces),
                                face_regions=regions, boundary_ids=boundaries,
                                region_grain_ids=ids,
                                interface_faces=np.flatnonzero(regions[:,1] >= 0))
    boundary = extract_boundary_complex(partition)
    return VoronoiSurfaceMesh(centers.copy(), box.copy(), ids.copy(), boundary,
                              boundary.triangulate(include_exterior=True))
