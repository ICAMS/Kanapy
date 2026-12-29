"""Fixed-topology statistical morphing of star-shaped grains."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations_with_replacement
import json
import warnings
from time import perf_counter

import numpy as np

from .gb_shape_energy import edge_groups, edge_shape_energy, mesh_penalties, shape_gradient
from .gb_smoothness import face_neighbors, bending_energy
from .initialization import lattice_bias, perturb_centers, pitch_metric, select_lattice
from .grain_moments import _incidence, grain_moments
from .voronoi_surface import build_voronoi_surface


@dataclass
class MorphResult:
    mesh: object
    history: list
    status: str
    trajectory: np.ndarray
    anchors: np.ndarray
    rejections: list
    collision_seconds: float


def _set_points(mesh, points):
    """Synchronize the triangle and boundary vertex coordinates.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    points : ndarray
        Cartesian node coordinates with shape (n, 3).

    Returns
    -------
    None
        Updates the surface and boundary point arrays on the mesh.
    """
    mesh.surface.points = points.copy()
    mesh.boundary.points = points[:len(mesh.boundary.points)].copy()


def _in_domain(mesh, trial):
    """Check finite bounds or periodic translations.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    trial : ndarray
        Trial surface node coordinates.

    Returns
    -------
    bool
        Whether the trial respects the domain and image constraints.
    """
    if mesh.periodic is not None:
        mesh.periodic.check(trial, mesh.box_size)
        return True
    tol = 1.e-10*mesh.box_size.max()
    return np.all(trial >= -tol) and np.all(trial <= mesh.box_size+tol)


def _fixed(mesh):
    """Identify coordinates fixed by the simulation walls.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    ndarray
        Boolean mask of constrained coordinate components.
    """
    x = mesh.surface.points
    if mesh.periodic is not None:
        return np.zeros_like(x, dtype=bool)
    tol = 1.e-10*mesh.box_size.max()
    return (np.abs(x) < tol) | (np.abs(x-mesh.box_size) < tol)


def _det(a, b, c):
    """Compute the determinant of each edge triple.

    Parameters
    ----------
    a : ndarray
        First batch of edge vectors.
    b : ndarray
        Second batch of edge vectors.
    c : ndarray
        Third batch of edge vectors.

    Returns
    -------
    ndarray
        Signed scalar triple products for the paired vectors.
    """
    return np.einsum('ij,ij->i', a, np.cross(b, c))


def _tet_penalty(points, tri, origins, weight):
    """Half mean squared log deficit below a mean ratio of 0.2, for fixed anchors.

    Parameters
    ----------
    points : ndarray
        Cartesian node coordinates with shape (n, 3).
    tri : ndarray
        Triangle connectivity with three point indices per row.
    origins : ndarray
        Interior anchor for each oriented triangle.
    weight : float
        Penalty coefficient for small tetrahedral mean ratios.

    Returns
    -------
    tuple
        Energy, nodal gradient and per-tetrahedron mean ratios.
    """
    xyz = points[tri]-origins[:, None]
    a, b, c = xyz.transpose(1, 0, 2)
    det = _det(a, b, c)
    # Sum of squared lengths of all six edges.
    edges = 4*(xyz**2).sum(axis=(1, 2))-(xyz.sum(axis=1)**2).sum(axis=1)
    quality = 12*(det/2)**(2/3)/edges
    active = quality < .2
    grad = np.zeros_like(points)
    if not weight or not active.any():
        return 0., grad, quality
    residual = np.log(quality[active]/.2)
    x = xyz[active]
    a, b, c = x.transpose(1, 0, 2)
    jac = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=1)
    dlog = (2/3)*jac/det[active, None, None]
    dlog -= 2*(4*x-x.sum(axis=1, keepdims=True))/edges[active, None, None]
    np.add.at(grad, tri[active], weight/len(tri)*residual[:, None, None]*dlog)
    return float(.5*weight*(residual@residual)/len(tri)), grad, quality


def _safe(old, new, tri, origins, minimum, new_origins=None):
    """Sufficient lower bound along linear motion via cubic Bernstein coefficients.

    Each tet cones a triangle to its fixed or linearly moving anchor.
    The initial partition is conforming. Box walls stay on their respective
    planes, or translated periodic images move together on the flat torus.
    All three free vectors are affine in time. Collect mixed terms by degree.

    Parameters
    ----------
    old : ndarray
        Initial point positions.
    new : ndarray
        Proposed point positions.
    tri : ndarray
        Triangle connectivity with three point indices per row.
    origins : ndarray
        Interior anchor for each oriented triangle.
    minimum : array_like
        Lower determinant limits for the tetrahedra.
    new_origins : ndarray, optional
        Proposed positions of moving anchors.

    Returns
    -------
    bool
        Whether all determinant bounds hold along the step.
    """
    a, b, c = (old[tri]-origins[:, None]).transpose(1, 0, 2)
    if new_origins is None:
        new_origins = origins
    u, v, w = (new[tri]-new_origins[:, None]).transpose(1, 0, 2)
    return (np.all(_det(u, v, w) > minimum)
            and np.all((_det(u,b,c)+_det(a,v,c)+_det(a,b,w)) > 3*minimum)
            and np.all((_det(a,v,w)+_det(u,b,w)+_det(u,v,c)) > 3*minimum))


def _validate(mesh, m, anchors):
    """Check oriented shell incidence, boundary planes and positive star volumes.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    m : GrainMoments
        Current grain moments and oriented incidence.
    anchors : ndarray
        Interior star points in grain order.

    Returns
    -------
    ndarray
        Positive determinants of the reference star tetrahedra.
    """
    rows, tri = m.rows, m.oriented
    start, end = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    edges = np.column_stack((rows.repeat(3), start, end))
    unique = np.unique(edges, axis=0)
    if (len(unique) != len(edges) or
            not np.array_equal(unique, np.unique(edges[:, [0,2,1]], axis=0))):
        raise ValueError('Open or nonmanifold shell')
    x, box = mesh.surface.points, mesh.box_size
    tol = box.max()*1.e-10
    ext = mesh.surface.boundary_ids
    outside = np.array([b is None for a, b in mesh.surface.face_grains])
    if (np.any(ext < 0) or np.any(ext > 6) or not np.array_equal(ext > 0, outside)):
        raise ValueError('Inconsistent exterior incidence')
    if mesh.periodic is not None:
        p = mesh.periodic
        p.check(x, box)
        first = mesh.surface.triangles
        second = p.opposite[:, ::-1]
        delta = p.face_shifts[mesh.surface.source_faces]
        if (outside.any() or not np.array_equal(p.master[first], p.master[second])
                or np.any(p.shifts[first]-p.shifts[second] != delta[:, None])):
            raise ValueError('Inconsistent periodic interface correspondence')
    elif np.any(x < -tol) or np.any(x > box+tol):
        raise ValueError('Outside box')
    for face in range(6):
        xyz = x[mesh.surface.triangles[ext == face+1], face//2]
        if np.any(np.abs(xyz-box[face//2]*(face % 2)) > tol):
            raise ValueError('Exterior face off boundary')
    vol = np.prod(box)
    if abs(m.volumes.sum()-vol) > 1.e-9*vol:
        raise ValueError('Box volume mismatch')
    det = _det(*(x[tri]-anchors[rows, None]).transpose(1, 0, 2))
    if not np.all(det > 1.e-12*vol/len(m.ids)):
        raise ValueError('Nonpositive or unresolved star tetrahedron')
    return det


def star_tets(mesh, anchors=None):
    """Return conforming tet points, connectivity and grain IDs.

    Use result.anchors for a morphed mesh. Current centroids (default) need
    not remain inside the star kernels after substantial deformations.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    anchors : ndarray, optional
        Interior star points in grain order.

    Returns
    -------
    tuple
        Node coordinates, four-node connectivity and grain ID per tetrahedron.
    """
    m = grain_moments(mesh)
    anchors = m.centroids if anchors is None else np.asarray(anchors)
    _validate(mesh, m, anchors)
    x = mesh.surface.points
    return (np.vstack((x, anchors)), np.column_stack((len(x)+m.rows, m.oriented)),
            m.ids[m.rows])


def bcc_mesh(n, box_length, seed=0, *, jitter=.006, sublattice_offset=(0., 0., 0.),
             count_tolerance=0., boundary_inset=None, size_variance=0., periodic=False,
             target=None, anisotropy=0., center_wave=0., center_jitter=0.):
    """Shifted BCC array with optional target-driven anisotropy. seed=None disables jitter.

    periodic=True uses whole grains with integer image shifts, at least
    two repeats per axis and no boundary inset. The nonperiodic default
    inset is .25 for the cubic search and zero for anisotropic arrays.

    With anisotropy in (0, 1], use target (a 3D descriptor) to select
    axis pitches within the count window and a shared Voronoi metric.
    Prefer complete sublattices with at most a 3:1 repeat count ratio.
    center_wave applies one transverse sine period across the box per
    axis. center_jitter adds seeded uniform noise. Both amplitudes are
    fractions of each local pitch and their sum must be below .25.
    The following cubic search rules apply when anisotropy is zero.

    Two sites per rectangular cell at 1/4 and 3/4. Prefer exact counts where
    longest/shortest cell extent is at most 5/3. Include a second family
    (corner sites plus body centers) for odd counts and small fixtures.
    Before tessellation, translate the first and second sublattices by
    opposite offsets in fractions of the cell pitches. For the 3×3×4
    array try (.1, .1, 0.) to eliminate four-grain lines. Node jitter
    applied after tessellation cannot change junction incidence.

    With a positive relative count_tolerance, prefer the most cubic array
    within that fraction of n, then the closest count. If none qualify,
    retain the nearest-count rule. boundary_inset measures the unshifted
    outer site distance from each box face in units of the cell pitch.
    Reducing it exposes more of the second sublattice on the box faces.
    Zero places the unshifted outer sites on the walls. Offsets may exceed
    the inset. Only the Voronoi cells are clipped, never the sites. Each
    site must retain a positive-volume cell inside the box.

    size_variance sets the population variance of log(D_new / D_reference)
    for volume-equivalent diameters after jitter. For instance .0025 means
    5% log scatter. The realized total variance also includes boundary clipping.
    An infeasible deformation raises ValueError instead of reducing the target.

    Parameters
    ----------
    n : int
        Requested grain count before lattice rounding.
    box_length : float
        Side length of the cubic RVE in the same units as grain diameters.
    seed : int, optional
        Seed controlling the random sequence.
    jitter : float, optional
        Nodal displacement amplitude relative to mean spacing.
    sublattice_offset : array_like, optional
        Opposite sublattice shifts as fractions of cell pitch.
    count_tolerance : float, optional
        Relative grain count window for the lattice search.
    boundary_inset : float, optional
        Outer site distance to the walls in pitch units.
    size_variance : float, optional
        Requested variance of the change in log equivalent diameter.
    periodic : bool, optional
        Apply periodic boundary conditions along all three axes.
    target : dict, optional
        Number-weighted three-dimensional target laws and provenance.
    anisotropy : float, optional
        Strength of the aspect and tilt bias between zero and one.
    center_wave : float, optional
        Peak transverse wave displacement in pitch units.
    center_jitter : float, optional
        Uniform random site displacement bound in pitch units.

    Returns
    -------
    VoronoiSurfaceMesh
        Initial triangulated grain boundaries and junction topology.
    """
    if periodic and (boundary_inset is not None or n < 16):
        raise ValueError('Periodic BCC requires at least 16 grains and no boundary inset')
    if not np.isfinite(box_length) or box_length <= 0:
        raise ValueError('Expected positive finite box length')
    if boundary_inset is None:
        boundary_inset = 0. if not periodic and anisotropy else .25
    if n < 1 or not np.isfinite(jitter) or jitter < 0:
        raise ValueError('Positive grain count and finite nonnegative jitter required')
    if not 0 <= count_tolerance < 1 or not 0 <= boundary_inset <= .25:
        raise ValueError('Expected count_tolerance in [0,1) and boundary_inset in [0,.25]')
    if not 0 <= anisotropy <= 1:
        raise ValueError('Expected anisotropy in [0, 1]')
    if not (0 <= center_wave and 0 <= center_jitter and center_wave+center_jitter < .25):
        raise ValueError('Center perturbations must be nonnegative and total below .25 pitches')
    limit = int(np.ceil(2*n**(1/3)))+1
    candidates = []
    for shape in combinations_with_replacement(range(2 if periodic else 1, limit), 3):
        if shape[-1]/shape[0] > (3 if anisotropy else 5/3):
            continue
        dims = np.array(shape)
        for corner in ((False,) if periodic else (False, True)):
            count = np.prod(dims) + np.prod(dims+int(corner))
            candidates.append((abs(n-count), shape[-1]/shape[0], shape, corner))
    if anisotropy:
        bias, shear = lattice_bias(target, anisotropy)
        shape, corner = select_lattice(candidates, bias, n, count_tolerance, boundary_inset)
    else:
        eligible = [c for c in candidates if c[0] <= n*count_tolerance]
        _, _, shape, corner = (min(eligible, key=lambda c: (c[1], c[0], c[2], c[3]))
                               if eligible else min(candidates))
    dims = np.array(shape)
    box = np.full(3, box_length, dtype=float)
    grid = np.indices(shape).reshape(3,-1).T
    if corner:
        sites = np.vstack((np.indices(dims+1).reshape(3,-1).T, grid+.5))
    else:
        sites = np.vstack((grid, grid+.5))
    span = dims if corner else dims-.5
    pitches = span + 2*boundary_inset
    seeds = (sites+boundary_inset)/pitches
    offset = np.asarray(sublattice_offset, dtype=float)
    if (offset.shape != (3,) or not np.isfinite(offset).all()
            or np.any(abs(offset) >= .25)):
        raise ValueError('Expected three finite sublattice offsets with magnitude below .25')
    split = len(seeds) - len(grid)
    pitch = 1/pitches
    seeds[:split] += pitch*offset
    seeds[split:] -= pitch*offset
    metric = pitch_metric(pitches, bias, shear) if anisotropy else None
    if center_wave or center_jitter:
        seeds = perturb_centers(seeds, pitch, center_wave, center_jitter, seed)
        if periodic:
            seeds %= 1.
    if periodic:
        from .gb_periodic import periodic_voronoi
        mesh = periodic_voronoi(seeds, box, dims, metric=metric)
    else:
        mesh = build_voronoi_surface(seeds*box, box, allow_exterior_sites=True, metric=metric)
    m = grain_moments(mesh)
    det = _validate(mesh, m, m.centroids)
    if seed is not None and jitter:
        x = mesh.surface.points
        delta = np.random.default_rng(seed).uniform(-1, 1, x.shape)
        if periodic:
            delta = delta[mesh.periodic.master]
        delta[_fixed(mesh)] = 0.
        delta *= jitter*box_length/len(m.ids)**(1/3)
        for _ in range(32):
            trial = x+delta
            if (_in_domain(mesh, trial)
                    and _safe(x, trial, m.oriented, m.centroids[m.rows], .5*det)):
                _set_points(mesh, trial)
                break
            delta *= .5
        else:
            raise ValueError('Could not perturb BCC reference')
    if size_variance != 0:
        mesh = randomize_sizes(mesh, size_variance, seed)
    if anisotropy or center_wave or center_jitter:
        moments = grain_moments(mesh)
        _, _, quality = _tet_penalty(mesh.surface.points, moments.oriented,
                                     moments.centroids[moments.rows], 0.)
        poor = np.count_nonzero(quality < .1)
        if poor:
            warnings.warn(f'{poor} initial tetrahedra have mean ratio below 0.1 '
                          f'(minimum {quality.min():.3g}). Check sublattice offsets, '
                          'center amplitudes and count tolerance.', RuntimeWarning, stacklevel=2)
    return mesh


def randomize_sizes(mesh, size_variance, seed=0):
    """Return a smooth random deformation preserving connectivity and box walls.

    Use a random potential with wavelengths of at least two grain spacings.
    Clipped meshes have zero wall-normal motion. Periodic meshes use integer
    Fourier modes with random phases and equal displacement on each copy.
    Scale one fixed realization to match the requested log diameter variance.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    size_variance : float
        Requested variance of the change in log equivalent diameter.
    seed : int, optional
        Seed controlling the random sequence.

    Returns
    -------
    VoronoiSurfaceMesh
        Independent mesh with the requested diameter variation.
    """
    from scipy.optimize import brentq

    if not np.isfinite(size_variance) or size_variance < 0:
        raise ValueError('size_variance must be finite and nonnegative')
    if not size_variance:
        return deepcopy(mesh)
    if seed is None:
        raise ValueError('Provide a seed for randomized grain sizes')
    m = grain_moments(mesh)
    if len(m.ids) < 2:
        raise ValueError('Size variation requires multiple grains')
    x, box = mesh.surface.points, mesh.box_size
    det = _validate(mesh, m, m.centroids)
    tri, rows = m.oriented, m.rows
    origins = m.centroids[rows]
    h = np.cbrt(np.prod(box)/len(m.ids))
    rng = np.random.default_rng(seed)
    displacement = np.zeros_like(x)
    periodic = mesh.periodic is not None
    limit = np.maximum(2, np.floor(box/h/(2 if periodic else 1)).astype(int)+1)
    for mode in rng.integers(1-limit if periodic else 0, limit, size=(96, 3)):
        k = mode*np.pi/box * (2 if periodic else 1)
        if not mode.any() or np.linalg.norm(k)*h > 1.01*np.pi:
            continue
        if periodic:
            phase = x @ k + rng.uniform(0., 2*np.pi)
            displacement += rng.normal()*np.sin(phase[:, None])*k/(k @ k)
            continue
        phase = x*k
        cos = np.cos(phase)
        displacement += (rng.normal() * k / (k @ k) * np.sin(phase)
                         * cos[:, [1,2,0]] * cos[:, [2,0,1]])
    if periodic:
        displacement = displacement[mesh.periodic.master]
    displacement[_fixed(mesh)] = 0

    # Signed cell volumes are cubic along linear nodal paths. Evaluate the
    # coefficients once, then calibrate the amplitude using grain arrays only.
    a,b,c = (x[tri]-origins[:, None]).transpose(1,0,2)
    u,v,w = displacement[tri].transpose(1,0,2)
    def relative(d):
        """Accumulate relative grain volumes from tetrahedral determinants.

        Parameters
        ----------
        d : ndarray
            Trial determinants in oriented triangle order.

        Returns
        -------
        ndarray
            Ratio of trial to reference volume for each grain.
        """
        return np.bincount(rows, weights=d)/(6*m.volumes)
    linear = relative(_det(u,b,c)+_det(a,v,c)+_det(a,b,w))
    quadratic = relative(_det(u,v,c)+_det(u,b,w)+_det(a,v,w))
    cubic = relative(_det(u,v,w))
    def residual(t):
        """Evaluate the variance residual for a trial deformation.

        Parameters
        ----------
        t : float
            Trial amplitude of the random displacement field.

        Returns
        -------
        float
            Log diameter variance error or a positive infeasibility marker.
        """
        ratio = 1+t*(linear+t*(quadratic+t*cubic))
        if np.any(ratio <= 0):
            return 1.
        return np.log(ratio).var()/9-size_variance

    if linear.std() < 1.e-12:
        raise ValueError('Unresolved size variation for this mesh and seed')
    upper = 3*np.sqrt(size_variance)/linear.std()
    for _ in range(10):
        if residual(upper) >= 0:
            break
        upper *= 1.5
    else:
        raise ValueError('Cannot reach size_variance with this displacement field')
    trial = x + brentq(residual, 0., upper)*displacement
    if not _in_domain(mesh, trial):
        raise ValueError('size_variance moves nodes outside the box')
    new = grain_moments(mesh, points=trial)
    if not _safe(x, trial, tri, origins, .05*det, new.centroids[rows]):
        raise ValueError('size_variance exceeds the safe deformation for this mesh and seed')
    out = deepcopy(mesh)
    _set_points(out, trial)
    _validate(out, new, new.centroids)
    return out


def morph(mesh, target, max_steps=50, weights=(1.,1.,1.), *, shape=.2,
          junction=.05, bending=.05, quality_target=.55, length_target=.2, initial_step=.04,
          gradient_tolerance=1.e-8, max_backtracks=16, min_det_ratio=.05,
          edge_balance=0., prolate_weight=0., minor_axis_weight=.5, out_of_plane_weight=.5,
          tet_quality_weight=0.):
    """Minimize statistical and mesh losses by feasible gradient descent.

    initial_step bounds the largest nodal movement as a fraction of h.
    min_det_ratio protects each star determinant relative to its initial value.
    A fixed cone point per grain limits the accessible shapes. The geometric
    guard bounds the whole step by positive Bernstein coefficients. Near this
    constraint, taper node mobility using the smallest incident determinant
    slack. Stationarity refers to the unscaled box-projected gradient.
    The input surface is unchanged. History and trajectory include step zero.
    With prolate_weight=1 the aspect term fits major/intermediate axis ratios.
    minor_axis_weight penalizes unequal transverse axes and out_of_plane_weight
    penalizes major-axis inclination relative to the xy plane.
    tet_quality_weight activates a log penalty for tetrahedra with mean
    ratio below 0.2. The determinant guard remains active independently.
    edge_balance penalizes differences in mean log aspect ratio and relative
    axial variance between grains on each edge direction and interior grains.
    It is inactive when either population is absent.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    target : dict
        Number-weighted three-dimensional target laws and provenance.
    max_steps : int, optional
        Maximum number of accepted steps.
    weights : array_like, optional
        Weights for diameter, aspect ratio and tilt losses, in that order.
    shape : float, optional
        Strength of the triangle quality penalty.
    junction : float, optional
        Strength of the short junction penalty.
    bending : float, optional
        Weight of the neighbouring triangle bending penalty.
    quality_target : float, optional
        Target dimensionless triangle quality.
    length_target : float, optional
        Minimum target junction length relative to mean grain spacing.
    initial_step : float, optional
        Starting scale for the gradient descent step.
    gradient_tolerance : float, optional
        Stopping threshold on the gradient.
    max_backtracks : int, optional
        Maximum trial reductions per step.
    min_det_ratio : float, optional
        Minimum allowed fraction of each reference determinant.
    edge_balance : float, optional
        Weight for balancing edge and interior grain shapes.
    prolate_weight : float, optional
        Fraction of the aspect objective assigned to the prolate model.
    minor_axis_weight : float, optional
        Relative penalty for unequal transverse axes.
    out_of_plane_weight : float, optional
        Relative penalty for major axes tilted out of the xy plane.
    tet_quality_weight : float, optional
        Weight for the low-quality tetrahedron penalty.

    Returns
    -------
    MorphResult
        Optimized mesh, reference anchors, trajectory, energy history and rejection
        diagnostics.
    """
    from .objective import loss_gradient
    if (not np.isfinite([shape, junction, bending, edge_balance, tet_quality_weight, quality_target, length_target, initial_step,
                         gradient_tolerance, min_det_ratio]).all()
            or min(shape, junction, bending, edge_balance, tet_quality_weight, gradient_tolerance, max_steps, max_backtracks) < 0
            or not 0 < quality_target <= 1 or not 0 < min_det_ratio < 1
            or min(length_target, initial_step) <= 0):
        raise ValueError('Invalid morphing parameters')
    images = mesh.periodic
    if images is not None and edge_balance:
        raise ValueError('Edge balance is undefined for periodic grains')
    x = mesh.surface.points.copy()
    box = mesh.box_size
    incidence = _incidence(mesh)
    m = grain_moments(mesh, incidence=incidence)
    anchors = m.centroids
    reference = _validate(mesh, m, anchors)
    threshold = np.maximum(min_det_ratio*reference, 1.e-12*np.prod(box)/len(m.ids))
    origins = anchors[m.rows]
    fixed = _fixed(mesh)
    h = np.cbrt(np.prod(box)/len(m.ids))
    rejections, history, trajectory = [], [], []
    collision_seconds = 0.

    pairs = face_neighbors(mesh)
    groups = edge_groups(mesh, m.ids) if edge_balance else None

    def evaluate(points):
        """Assemble the statistical objective and mesh penalties.

        Parameters
        ----------
        points : ndarray
            Cartesian node coordinates with shape (n, 3).

        Returns
        -------
        tuple
            Energy components and constrained nodal gradient at the trial positions.
        """
        moments = grain_moments(mesh, points=points, incidence=incidence)
        energy, dV, dC, stats = loss_gradient(
            moments.volumes, moments.covariances, target, weights, prolate_weight=prolate_weight,
            minor_axis_weight=minor_axis_weight, out_of_plane_weight=out_of_plane_weight)
        parts, grad = mesh_penalties(mesh, points, shape, junction,
                                     quality_target, length_target)
        parts["bending"], bend_grad = bending_energy(mesh, points, pairs, bending)
        if tet_quality_weight:
            parts['tet_quality'], correction, quality = _tet_penalty(
                points, m.oriented, origins, tet_quality_weight)
            stats['min_mean_ratio'] = float(quality.min())
            stats['tets_below_01'] = int(np.count_nonzero(quality < .1))
            grad += correction
        if edge_balance:
            parts['edge_balance'], correction = edge_shape_energy(
                moments.covariances, groups, edge_balance)
            dC += correction
        grad += bend_grad
        grad += shape_gradient(mesh, moments, dV, dC, points=points)
        if images is not None:
            grad = images.reduce_gradient(grad)
        grad[fixed] = 0.
        return dict(stats, **parts, energy=float(energy+sum(parts.values()))), grad

    row, grad = evaluate(x)
    step = 0.
    status = 'max_steps'
    for k in range(max_steps+1):
        peak = np.linalg.norm(grad, axis=1).max()
        history.append(dict(row, iteration=k, step=step, gradient=float(h*peak)))
        trajectory.append(x)
        if h*peak <= gradient_tolerance:
            status = 'stationary'
            break
        if k and step <= 1.e-10:
            status = ('geometry_limited' if rejections and rejections[-1]['reason'] == 'geometry'
                      else 'stagnated')
            break
        if k == max_steps:
            break
        # A retained step is measured in units of h, independent of the loss scale.
        step = initial_step if k == 0 else min(initial_step, 1.4*step)
        # A single nearly active determinant should not stall distant nodes.
        # Taper diagonal mobility over the last quarter of the admissible range.
        det = _det(*(x[m.oriented]-origins[:, None]).transpose(1, 0, 2))
        slack = (det-threshold)/(reference-threshold)
        mobility = np.ones(len(x))
        np.minimum.at(mobility, m.oriented, 4*slack[:, None])
        if images is not None:
            np.minimum.at(mobility, images.master, mobility.copy())
        direction = -grad*mobility[:, None]
        if images is not None:
            direction = direction[images.master]
        speed = np.max(np.linalg.norm(direction, axis=1))
        if speed*h <= gradient_tolerance:
            status = 'geometry_limited'
            break
        direction *= h/speed
        slope = (direction*grad).sum()
        for attempt in range(max_backtracks+1):
            trial = x+step*direction
            start = perf_counter()
            safe = (_in_domain(mesh, trial)
                    and _safe(x, trial, m.oriented, origins, threshold))
            collision_seconds += perf_counter()-start
            if safe:
                proposal, g = evaluate(trial)
                if (proposal['energy'] < row['energy']
                        and proposal['energy'] <= row['energy']+1.e-4*step*slope):
                    x, row, grad = trial, proposal, g
                    break
            rejections.append(dict(iteration=k+1, step=step,
                                   reason='energy' if safe else 'geometry'))
            step *= .5
        else:
            status = 'geometry_limited' if not safe else 'line_search_failed'
            break

    output = deepcopy(mesh)
    _set_points(output, x)
    return MorphResult(output, history, status, np.asarray(trajectory), anchors,
                       rejections, collision_seconds)


def save_replay(result, path):
    """Write all accepted states, labels and rejection metadata without pickle.

    Parameters
    ----------
    result : MorphResult
        Grain-boundary mesh, fixed anchors and optimization history.
    path : str or pathlib.Path
        Destination file path.

    Returns
    -------
    None
        Writes the replay archive to disk.
    """
    mesh = result.mesh
    outside = min(-1, int(min(mesh.grain_ids))-1)
    pairs = [(a, b if b is not None else outside) for a,b in mesh.surface.face_grains]
    p = mesh.periodic
    extra = {} if p is None else dict(master=p.master, shifts=p.shifts,
                                      opposite=p.opposite, face_shifts=p.face_shifts,
                                      dimensions=p.dimensions, source_faces=mesh.surface.source_faces)
    np.savez_compressed(path, **extra, points=result.trajectory, grain_ids=np.sort(mesh.grain_ids),
                        triangles=mesh.surface.triangles, face_grains=np.asarray(pairs),
                        boundary_ids=mesh.surface.boundary_ids, exterior=outside,
                        box=mesh.box_size, anchors=result.anchors, status=result.status,
                        history=json.dumps(result.history, default=lambda x: x.tolist()),
                        rejections=json.dumps(result.rejections),
                        collision_seconds=result.collision_seconds)
