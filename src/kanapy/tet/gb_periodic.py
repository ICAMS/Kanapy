"""Periodic Voronoi interfaces and their whole-grain representatives."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import Voronoi, cKDTree

from .._geometry.apd_boundary import APDBoundaryComplex, BoundaryPatch, JunctionCurve
from .voronoi_surface import VoronoiSurfaceMesh


@dataclass
class PeriodicImages:
    """Zero-based master indices, integer translations and second shell winding."""
    master: np.ndarray
    shifts: np.ndarray
    opposite: np.ndarray
    face_shifts: np.ndarray
    dimensions: np.ndarray

    def check(self, points, box):
        """Check that all copies coincide with their translated master nodes.

        Parameters
        ----------
        points : ndarray
            Cartesian node coordinates with shape (n, 3).
        box : array_like
            Physical box lengths along x, y and z.

        Returns
        -------
        None
            Successful validation leaves the inputs unchanged.
        """
        if not np.allclose(points, points[self.master]+self.shifts*box,
                           rtol=0, atol=1e-10*max(box)):
            raise ValueError('Inconsistent periodic node images')

    def reduce_gradient(self, gradient):
        """Chain rule for the independent nodes. Copies carry zero partials.

        Parameters
        ----------
        gradient : ndarray
            Derivatives with respect to the expanded nodal coordinates.

        Returns
        -------
        ndarray
            Gradient combined over each equivalence class.
        """
        result = np.zeros_like(gradient)
        np.add.at(result, self.master, gradient)
        return result


def _representatives(x, periodic=False):
    """Weld coincident points in unit coordinates with or without translations.

    Parameters
    ----------
    x : ndarray
        Point positions in unit cell coordinates.
    periodic : bool, optional
        Apply periodic boundary conditions along all three axes.

    Returns
    -------
    ndarray
        Representative vertex index for every input point.
    """
    if periodic:
        wrapped = np.mod(x, 1.)
        wrapped[wrapped == 1.] = 0.  # tiny negative inputs can round up
        tree = cKDTree(wrapped, boxsize=1.)
    else:
        tree = cKDTree(x)
    pairs = tree.query_pairs(1.e-9, output_type='ndarray')
    root = np.arange(len(x))
    # Every coincidence class must be a clique at this tolerance.
    np.minimum.at(root, pairs[:, 1], pairs[:, 0])
    if np.any(root[pairs[:, 0]] != root[pairs[:, 1]]):
        raise ValueError('Ambiguous periodic Voronoi vertex coincidence')
    return root


def _boundary(points, faces, pairs, master, shifts):
    """Build junction incidence on the quotient while retaining local edge lengths.

    Parameters
    ----------
    points : array_like
        Point coordinates with xyz in the final dimension.
    faces : iterable
        Polygon vertex loops.
    pairs : array_like
        Grain identifiers on the two sides of each face.
    master : array_like
        Representative node index for each periodic copy.
    shifts : ndarray
        Integer lattice translations relative to the master nodes.

    Returns
    -------
    APDBoundaryComplex
        Periodic face and junction topology.
    """
    vertices = defaultdict(set)
    edges = {}
    shells = defaultdict(list)
    patches = []
    for i, (face, pair) in enumerate(zip(faces, pairs)):
        shells[pair[0]].append((i, 1))
        shells[pair[1]].append((i, -1))
        patches.append(BoundaryPatch(pair, 0, np.array([i])))
        for a, b in zip(face, np.roll(face, -1)):
            vertices[master[a]].update(pair)
            if master[a] > master[b]:
                a, b = b, a
            key = (master[a], master[b], *(shifts[b]-shifts[a]))
            edges.setdefault(key, ((a, b), set()))[1].update(pair)
    lines = np.array([e for e, _ in edges.values()])
    grains = tuple(tuple(sorted(g)) for _, g in edges.values())
    if any(len(g) < 3 for g in grains):
        raise ValueError('Incomplete periodic junction')
    return APDBoundaryComplex(
        points, tuple(faces), np.arange(len(faces)), tuple(pairs),
        np.zeros(len(faces), dtype=np.int8), tuple(patches),
        {k: (tuple(v),) for k, v in shells.items()}, lines, grains,
        tuple(JunctionCurve(e, g) for e, g in zip(lines, grains)),
        np.array(sorted(vertices)), {v: tuple(sorted(gs)) for v, gs in vertices.items()},
        np.empty(0, int), np.empty((0, 2), int))


def periodic_voronoi(seeds, box, dimensions, *, metric=None):
    """Triangulate each central seed's contacts with larger IDs once.

    Seeds are fractional in a cubic lattice. Every second incidence is
    translated back to its own central shell, including the polygon centre.

    Parameters
    ----------
    seeds : ndarray
        Fractional site coordinates in the central cell.
    box : array_like
        Physical box lengths along x, y and z.
    dimensions : array_like
        BCC repeat counts in each direction.
    metric : ndarray, optional
        Common symmetric positive definite quadratic distance metric.

    Returns
    -------
    VoronoiSurfaceMesh
        Whole grain shells with paired periodic faces and nodes.
    """
    count = len(seeds)
    lattice = np.array([(0, 0, 0)] + [t for t in product((-1, 0, 1), repeat=3) if any(t)])
    cloud = (seeds[None]+lattice[:, None]).reshape(-1, 3)
    if metric is None:
        vor = Voronoi(cloud)
        vertices = vor.vertices
    else:
        transform = np.linalg.cholesky(metric)
        cloud = cloud @ transform
        vor = Voronoi(cloud)
        vertices = vor.vertices @ np.linalg.inv(transform)
    records = []
    for (a, b), polygon in zip(vor.ridge_points, vor.ridge_vertices):
        if a >= count or (b < count and a > b):
            a, b = b, a
        if a >= count or a > b % count:
            continue
        if a == b % count or -1 in polygon:
            raise ValueError('Unsupported self-contact or unbounded periodic grain')
        normal = cloud[b]-cloud[a]
        xyz = vor.vertices[polygon]
        if np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]) @ normal < 0:
            polygon = polygon[::-1]
        xyz = vertices[polygon]
        records.append(((a+1, b % count+1), lattice[b//count], xyz))
    records.sort(key=lambda r: (*r[0], *r[1]))
    pairs, offsets, polygons = zip(*records)
    offsets = np.array(offsets)
    # First weld in real space for the FE mesh, then modulo the repeat
    # vectors for periodic DOFs. Do not wrap individual shell coordinates.
    raw = np.vstack([np.vstack((p, p-t)) for p, t in zip(polygons, offsets)])
    ids, index = np.unique(_representatives(raw), return_inverse=True)
    coords = raw[ids]
    master = _representatives(coords, True)
    shifts = np.rint(coords-coords[master]).astype(int)
    faces, partners = [], {}
    start = 0
    for i, p in enumerate(polygons):
        end = start+2*len(p)
        face, other = index[start:end].reshape(2, -1)
        faces.append(face)
        partners.update({(i, v): w for v, w in zip(face, other)})
        start = end
    boundary = _boundary(coords*box, faces, pairs, master, shifts)
    surface = boundary.triangulate()
    extra = []
    center = len(coords)
    for i, face in enumerate(faces):
        if len(face) == 3:
            continue
        dest = center
        if offsets[i].any():
            dest = len(surface.points)+len(extra)
            extra.append(surface.points[center]-offsets[i]*box)
        partners[i, center] = dest
        center += 1
    if extra:
        surface.points = np.vstack((surface.points, extra))
    opposite = np.array([[partners[i, v] for v in tri[::-1]]
                         for i, tri in zip(surface.source_faces, surface.triangles)])
    x = surface.points/box
    master = _representatives(x, True)
    shifts = np.rint(x-x[master]).astype(int)
    images = PeriodicImages(master, shifts, opposite, offsets, dimensions)
    images.check(surface.points, box)
    return VoronoiSurfaceMesh(seeds*box, box, np.arange(1, count+1),
                              boundary, surface, images)


def display_faces(mesh):
    """Expose both skin partners, keeping the physical neighbour across each seam.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    tuple
        Display triangles, adjacent grains, source face indices and seam mask.
    """
    s, p = mesh.surface, mesh.periodic
    pairs = np.asarray(s.face_grains)
    seam = np.any(p.face_shifts[s.source_faces], axis=1)
    return (np.vstack((s.triangles, p.opposite[seam])),
            np.vstack((pairs, pairs[seam, ::-1])),
            np.r_[s.source_faces, s.source_faces[seam]],
            np.r_[seam, np.ones(seam.sum(), bool)])
