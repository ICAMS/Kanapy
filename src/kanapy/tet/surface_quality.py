"""Sample-independent geometric diagnostics for shared Voronoi surfaces."""
from dataclasses import dataclass
import numpy as np


@dataclass
class SurfaceQuality:
    """Arrays index boundary junction edges, boundary faces and surface triangles.

    Thresholds are geometric resolution choices, not validity certificates.
    Exterior faces are measured but excluded from problematic_faces.
    """
    reference_length: float
    junction_lengths: np.ndarray
    face_areas: np.ndarray
    triangle_min_angles: np.ndarray
    short_junctions: np.ndarray
    small_faces: np.ndarray
    acute_triangles: np.ndarray
    problematic_faces: np.ndarray
    apd_equality_residuals: np.ndarray | None = None
    apd_dominance_residuals: np.ndarray | None = None

    def summary(self):
        """Summarize junction, face and triangle quality.

        Returns
        -------
        dict
            Threshold violations and distribution summaries for surface features.
        """
        def percentiles(values):
            """Compute robust lower-tail statistics.

            Parameters
            ----------
            values : array_like
                Feature measurements in physical or normalized units.

            Returns
            -------
            dict
                Minimum, fifth percentile and median, or None for an empty sample.
            """
            if not len(values):
                return dict(min=None,p05=None,median=None)
            minimum,p05,median = np.percentile(values,[0,5,50])
            return dict(min=float(minimum),p05=float(p05),median=float(median))
        report = dict(reference_length=self.reference_length,
                      short_junctions=int(self.short_junctions.sum()),
                      small_internal_faces=int(self.small_faces.sum()),
                      acute_triangles=int(self.acute_triangles.sum()),
                      problematic_internal_faces=int(self.problematic_faces.sum()),
                      junction_length=percentiles(self.junction_lengths),
                      junction_length_over_h=percentiles(self.junction_lengths/self.reference_length),
                      triangle_min_angle_degrees=percentiles(self.triangle_min_angles))
        for label,values in (('equality',self.apd_equality_residuals),
                             ('dominance',self.apd_dominance_residuals)):
            if values is not None:
                report['apd_'+label] = dict(samples=len(values),
                    max=float(np.max(values)) if len(values) else None,
                    rms=float(np.sqrt(np.mean(values**2))) if len(values) else None)
        return report


def diagnose_surface(mesh, *, min_junction=.1, min_face_area=.02, min_angle=15., diagram=None):
    """Flag junctions shorter than min_junction*h and faces below min_face_area*h².

    h=(box volume / grain count)^(1/3); min_angle is in degrees. A GB polygon
    is also flagged when any of its centroid-fan triangles is below min_angle.
    This distinguishes small geometric faces from triangulation-quality issues.
    Optional diagram adds dimensionless APD residuals (cost/h²) at shared nodes
    and internal triangle centroids. Equality is incident cost spread; dominance
    is positive maximum incident cost minus the global minimum. These sampled
    geometric diagnostics are independent of the optimizer penalty coefficients.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    min_junction : float, optional
        Minimum junction length relative to mean grain spacing.
    min_face_area : float, optional
        Minimum face area relative to squared grain spacing.
    min_angle : float, optional
        Minimum accepted triangle angle in degrees.
    diagram : AnisotropicPowerDiagram, optional
        Grain metrics, positions and additive weights.

    Returns
    -------
    SurfaceQuality
        Per-feature measures and masks for short, small or acute features.
    """
    if (not np.isfinite([min_junction, min_face_area, min_angle]).all()
            or min_junction < 0 or min_face_area < 0 or not 0 <= min_angle <= 60):
        raise ValueError('Length/area thresholds must be nonnegative; angle must be in 0..60')
    b, s = mesh.boundary, mesh.surface
    h = float((np.prod(mesh.box_size)/len(mesh.grain_ids))**(1/3))
    edges = b.points[b.junction_edges]
    lengths = np.linalg.norm(edges[:,1]-edges[:,0], axis=1)
    xyz = s.points[s.triangles]
    angles = []
    for corner in range(3):
        u = xyz[:,(corner+1)%3]-xyz[:,corner]
        v = xyz[:,(corner+2)%3]-xyz[:,corner]
        angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v), axis=1),
                                            np.einsum('ij,ij->i',u,v))))
    minimum = np.min(angles, axis=0)
    # source_faces refers to boundary polygons for boundary.triangulate().
    areas = np.bincount(s.source_faces, weights=s.areas, minlength=len(b.faces))
    internal = b.boundary_ids == 0
    small = (areas < min_face_area*h*h) & internal
    acute = minimum < min_angle
    bad = small.copy()
    bad[s.source_faces[acute]] = True
    bad &= internal
    equality, dominance = None,None
    if diagram is not None:
        if set(diagram.grain_ids) != set(mesh.grain_ids) or not np.allclose(diagram.box_size,mesh.box_size):
            raise ValueError('Mesh and diagnostic APD must have matching grain IDs and box')
        columns = {g:i for i,g in enumerate(diagram.grain_ids)}
        incidence = {}
        for triangle,pair in zip(s.triangles,s.face_grains):
            for node in triangle:
                incidence.setdefault(int(node),set()).update(columns[g] for g in pair if g is not None)
        samples,groups = [],[]
        for node,grains in sorted(incidence.items()):
            if len(grains) >= 2:
                samples.append(s.points[node])
                groups.append(sorted(grains))
        for triangle,pair,boundary in zip(s.triangles,s.face_grains,s.boundary_ids):
            if boundary == 0:
                samples.append(s.points[triangle].mean(axis=0))
                groups.append([columns[g] for g in pair])
        costs = diagram.costs(np.asarray(samples).reshape(-1,3))/h**2
        equality = np.array([np.ptp(row[group]) for row,group in zip(costs,groups)])
        dominance = np.array([max(0.,row[group].max()-row.min()) for row,group in zip(costs,groups)])
    return SurfaceQuality(h, lengths, areas, minimum, lengths < min_junction*h,
                          small, acute, bad, equality, dominance)


def junction_statistics(mesh):
    """Count GB segments by grain incidence and sum their physical lengths.

    Segment counts depend on subdivision. Use length fractions for comparing
    meshes. A four-grain vertex alone does not count as a four-grain line.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    dict
        Counts and length fractions grouped by grain incidence order.
    """
    b = mesh.boundary
    order = np.array([len(g) for g in b.junction_edge_grains], dtype=int)
    xyz = b.points[b.junction_edges]
    lengths = np.linalg.norm(xyz[:, 1]-xyz[:, 0], axis=1)
    total = lengths.sum()
    return dict(counts={int(k): int((order == k).sum()) for k in np.unique(order)},
                lengths={int(k): float(lengths[order == k].sum()) for k in np.unique(order)},
                higher_order_length_fraction=float(lengths[order >= 4].sum()/total) if total else None,
                five_plus_vertices=sum(len(gs) >= 5 for gs in b.vertex_grains.values()))


def section_neighborhoods(mesh, height, axis=2):
    """Distinct grain neighbours on an axis-normal cut through the surface.

    Count a grain pair once if any of its triangles crosses the cut. Exclude
    grains touching the cut frame as focal grains from the interior summary.
    Use generic heights away from vertices. Disconnected pieces of the same
    grain share an ID. Different cuts through one RVE are correlated.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    height : float
        Plane coordinate in physical units.
    axis : int, optional
        Index of the section normal, 0, 1 or 2.

    Returns
    -------
    dict
        Planar neighbour sets, boundary exclusions and interior degrees.
    """
    if getattr(mesh, "periodic", None) is not None:
        raise ValueError("Periodic sections require tiled measurement windows")
    if axis not in (0, 1, 2) or not 0 < height < mesh.box_size[axis]:
        raise ValueError('Expected an interior cut along a coordinate axis')
    s = mesh.surface
    coords = s.points[:, axis]
    if np.any(np.abs(coords-height) <= 1e-12*mesh.box_size[axis]):
        raise ValueError('Cut passes through a mesh vertex, choose another height')
    positions = coords[s.triangles]
    spans = (positions.min(axis=1) < height) & (positions.max(axis=1) > height)
    neighbors, frame = {}, set()
    for i in np.flatnonzero(spans):
        a, b = s.face_grains[i]
        neighbors.setdefault(a, set())
        if b is None:
            frame.add(a)
        else:
            neighbors[a].add(b)
            neighbors.setdefault(b, set()).add(a)
    return dict(neighbors=neighbors, censored=frame,
                interior_degrees=[len(adj) for g, adj in neighbors.items() if g not in frame])


def periodic_neighborhoods(mesh):
    """Count unique IDs and contacts including distinct images, in grain ID order.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    dict
        Periodic grain degrees and contact counts including image multiplicity.
    """
    if mesh.periodic is None:
        raise ValueError('Expected a periodic mesh')
    neighbors = {g: set() for g in mesh.grain_ids}
    local = {g: set() for g in mesh.grain_ids}
    counts = dict.fromkeys(mesh.grain_ids, 0)
    for (a, b), shift in zip(mesh.boundary.face_grains, mesh.periodic.face_shifts):
        neighbors[a].add(b)
        neighbors[b].add(a)
        counts[a] += 1
        counts[b] += 1
        if not shift.any():
            local[a].add(b)
            local[b].add(a)
    seen = set()
    stack = [mesh.grain_ids[0]]
    while stack:
        g = stack.pop()
        if g not in seen:
            seen.add(g)
            stack.extend(local[g]-seen)
    return dict(degrees=np.array([len(gs) for gs in neighbors.values()]),
                contacts=np.array(list(counts.values())), connected=len(seen) == len(local))
