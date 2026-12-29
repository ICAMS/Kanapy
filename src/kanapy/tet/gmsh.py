"""Gmsh file export and optional in-memory SDK refinement."""
from collections import defaultdict
from contextlib import contextmanager
from inspect import signature
from pathlib import Path
from threading import Lock
from uuid import uuid4
import warnings

import numpy as np

from .gmsh_import import _node_map, _reconstruct
from .model import TetRVE


def _interfaces(model):
    """Cancel faces inside each grain and retain each shared triangle once.

    Parameters
    ----------
    model : TetRVE
        Mesh with positively oriented tetrahedra.

    Returns
    -------
    list
        Outward triangles, their owning grain and the opposite grain (or
        None on the outside of the physical patch).
    """
    triangles, owners = model._faces()
    # Group faces independently of winding, keeping outward orientation
    # for the signed surface loops of the two neighboring grains.
    keys = np.sort(triangles, axis=1)
    order = np.lexsort(keys.T[::-1])
    starts = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)),
                   len(order)]
    if np.any(np.diff(starts) > 2):
        raise ValueError('Non-manifold tetrahedral face')
    first, last = order[starts[:-1]], order[starts[1:] - 1]
    return [(triangles[i], int(owners[i]), None if i == j else int(owners[j]))
            for i, j in zip(first, last) if i == j or owners[i] != owners[j]]


def _periodic_pairs(model, faces):
    """Match exterior triangles by master nodes and relative image shifts.

    Parameters
    ----------
    model : TetRVE
        Whole-grain mesh with periodic node correspondence.
    faces : list
        Oriented interface records in Gmsh surface tag order.

    Returns
    -------
    list
        Slave and master surface tags with the translation from master to slave.
    """
    pending = {}
    pairs = []
    for tag, (face, _, other) in enumerate(faces, 1):
        if other is not None:
            continue
        nodes = face[np.lexsort((*model.shifts[face].T, model.master[face]))]
        shift = model.shifts[nodes[0]]
        key = (*model.master[nodes], *(model.shifts[nodes[1:]]-shift).ravel())
        if key not in pending:
            pending[key] = tag, shift
            continue
        previous, origin = pending.pop(key)
        delta = (shift-origin)*model.domain.size
        if tuple(delta) < (0, 0, 0):
            tag, previous, delta = previous, tag, -delta
        pairs.append((tag, previous, delta))
    if pending:
        raise ValueError('Unmatched periodic grain surfaces')
    return pairs


def _xyz(point):
    """Format three coordinates with double precision.

    Parameters
    ----------
    point : array_like
        Position or translation in domain units.

    Returns
    -------
    str
        Comma-separated Gmsh coordinates.
    """
    return ', '.join(format(v, '.17g') for v in point)


def _topology(model):
    """Build the shared signed incidence lists for both Gmsh workflows.

    Parameters
    ----------
    model : TetRVE
        Grain-labelled volume mesh.

    Returns
    -------
    tuple
        Boundary node rows, oriented edges, signed edge loops per triangle,
        signed triangle tags per grain and periodic surface pairs.
    """
    faces = _interfaces(model)
    pairs = _periodic_pairs(model, faces) if model.domain.periodic else []
    edges = {}
    shells = defaultdict(list)
    nodes = sorted({n for face, _, _ in faces for n in face})
    loops = []
    for tag, (face, grain, other) in enumerate(faces, 1):
        a, b, c = face+1
        loop = []
        for u, v in ((a, b), (b, c), (c, a)):
            key = min(u, v), max(u, v)
            edge = edges.setdefault(key, len(edges)+1)
            loop.append(edge if u < v else -edge)
        loops.append(loop)
        shells[grain].append(tag)
        if other is not None:
            shells[other].append(-tag)
    return nodes, edges, loops, shells, pairs


def _geometry(model, path, size):
    """Write a conforming piecewise planar grain complex.

    Parameters
    ----------
    model : TetRVE
        Grain-labelled tetrahedra.
    path : Path
        Destination geometry script.
    size : float
        Target edge length in domain units.

    Returns
    -------
    None
        Writes shared surfaces, grain volumes and periodic constraints to disk.
    """
    nodes, edges, loops, shells, pairs = _topology(model)
    with path.open('w', encoding='ascii') as out:
        out.write(f'// Kanapy grain geometry ({model.domain.unit})\n'
                  f'DefineConstant[ h = {{{size:.17g}, Min 0, Name "Mesh/Target size"}} ];\n'
                  'Mesh.MeshSizeMax = h;\nMesh.MshFileVersion = 4.1;\n')
        for n in nodes:
            out.write(f'Point({n+1}) = {{{_xyz(model.points[n])}, h}};\n')
        for (u, v), edge in edges.items():
            out.write(f'Line({edge}) = {{{u}, {v}}};\n')
        for tag, loop in enumerate(loops, 1):
            out.write(f'Curve Loop({tag}) = {{{", ".join(map(str, loop))}}};\n'
                      f'Plane Surface({tag}) = {{{tag}}};\n')
        for grain, tags in sorted(shells.items()):
            out.write(f'Surface Loop({grain}) = {{{", ".join(map(str, tags))}}};\n'
                      f'Volume({grain}) = {{{grain}}};\n'
                      f'Physical Volume("Grain_{grain}_Phase_{model.phases[grain]}", '
                      f'{grain}) = {{{grain}}};\n')
        for slave, master, delta in pairs:
            out.write(f'Periodic Surface {{{slave}}} = {{{master}}} '
                      f'Translate {{{_xyz(delta)}}};\n')


def _mesh(model, path):
    """Serialize the existing mesh in ASCII MSH 2.2 format.

    Parameters
    ----------
    model : TetRVE
        Model in physical coordinates.
    path : Path
        Destination mesh file.

    Returns
    -------
    None
        Writes nodes, linear tetrahedra and named grain groups.
    """
    with path.open('w', encoding='ascii') as out:
        out.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n')
        out.write(f'$PhysicalNames\n{len(model.phases)}\n')
        for g, phase in sorted(model.phases.items()):
            out.write(f'3 {g} "Grain_{g}_Phase_{phase}"\n')
        out.write(f'$EndPhysicalNames\n$Nodes\n{len(model.points)}\n')
        for i, (x, y, z) in enumerate(model.points, 1):
            out.write(f'{i} {x:.17g} {y:.17g} {z:.17g}\n')
        out.write(f'$EndNodes\n$Elements\n{len(model.tets)}\n')
        for i, (tet, g) in enumerate(zip(model.tets, model.grain_ids), 1):
            a, b, c, d = tet+1
            out.write(f'{i} 4 2 {g} {g} {a} {b} {c} {d}\n')
        out.write('$EndElements\n')


def write_gmsh(model, path, *, mesh_size=None):
    """Export a tetrahedral RVE for remeshing or subdivision in Gmsh.

    Parameters
    ----------
    model : TetRVE
        Generated or reloaded whole grains, each with a single closed shell.
    path : str or pathlib.Path
        Use .geo for new volume meshing or .msh for the existing tetrahedra.
    mesh_size : float, optional
        Positive target edge length for .geo in domain units. Defaults to
        one quarter of the cube root of the mean grain volume.

    Returns
    -------
    Path
        Written file. The source mesh and model attributes are unchanged.

    Notes
    -----
    Both formats use grain IDs as physical volume tags and include phase
    IDs in the names. Only .geo specifies periodic surface constraints.
    Neither format exports orientations or solver boundary conditions.
    """
    if not isinstance(model, TetRVE):
        raise TypeError('Gmsh export requires a TetRVE')
    path = Path(path)
    size = _check_size(model, mesh_size)
    if path.suffix.lower() == '.geo':
        _geometry(model, path, size)
    elif path.suffix.lower() == '.msh':
        if mesh_size is not None:
            raise ValueError('Use .geo to specify mesh_size')
        if model.domain.periodic:
            warnings.warn('MSH exports the physical patch without periodic constraints. '
                          'Use .geo for periodic meshing.', UserWarning, stacklevel=2)
        _mesh(model, path)
    else:
        raise ValueError('Expected .geo or .msh for Gmsh export')
    return path


def _check_size(model, mesh_size):
    """Resolve the target edge length and check the SDK tag range.

    Parameters
    ----------
    model : TetRVE
        Model providing the domain and grain IDs.
    mesh_size : float or None
        Requested edge length or None for automatic sizing.

    Returns
    -------
    float
        Positive edge length in domain units.
    """
    if max(model.phases) > np.iinfo(np.int32).max:
        raise ValueError('Gmsh volume tags must fit in a signed 32-bit integer')
    if mesh_size is None:
        return np.cbrt(np.prod(model.domain.size)/len(model.phases))/4
    if (np.ndim(mesh_size) or np.asarray(mesh_size).dtype.kind not in 'iuf'
            or not np.isfinite(mesh_size) or mesh_size <= 0):
        raise ValueError('mesh_size must be a positive finite length')
    return float(mesh_size)


_sdk_lock = Lock()


@contextmanager
def _sdk_model(gmsh, size):
    """Scope SDK model selection and global meshing options to one call.

    Parameters
    ----------
    gmsh : module
        Optional Gmsh Python SDK.
    size : float
        Maximum element size in domain units.

    Yields
    ------
    object
        Temporary current Gmsh model. Removes it on exit, restores changed
        settings and finalizes only sessions started here.
    """
    with _sdk_lock:
        owned = not gmsh.isInitialized()
        if owned:
            # The interruptible keyword is absent from some older bindings.
            kwargs = {'readConfigFiles': False}
            if 'interruptible' in signature(gmsh.initialize).parameters:
                kwargs['interruptible'] = False
            gmsh.initialize(**kwargs)
        try:
            previous = gmsh.model.getCurrent()
            options = {'General.Verbosity': 2, 'Mesh.MeshSizeMin': 0,
                       'Mesh.MeshSizeMax': size, 'Mesh.MeshSizeFactor': 1,
                       'Mesh.ElementOrder': 1, 'Mesh.RecombineAll': 0}
            saved = {k: gmsh.option.getNumber(k) for k in options}
            gmsh.model.add('kanapy_' + uuid4().hex)
            try:
                for key, value in options.items():
                    gmsh.option.setNumber(key, value)
                yield gmsh.model
            finally:
                gmsh.model.remove()
                if not owned:
                    gmsh.model.setCurrent(previous)
                    for key, value in saved.items():
                        gmsh.option.setNumber(key, value)
        finally:
            if owned:
                gmsh.finalize()


def _generate(sdk, model, size):
    """Construct the planar grain geometry and mesh the current SDK model.

    Parameters
    ----------
    sdk : object
        Current Gmsh model, populated in place.
    model : TetRVE
        Grain shells and translations to reproduce.
    size : float
        Target edge length.

    Returns
    -------
    list
        Periodic surface pairs for retrieving the new node correspondence.
    """
    nodes, edges, loops, shells, pairs = _topology(model)
    geo = sdk.geo
    for n in nodes:
        geo.addPoint(*model.points[n], size, int(n)+1)
    for (u, v), edge in edges.items():
        geo.addLine(int(u), int(v), edge)
    for tag, loop in enumerate(loops, 1):
        geo.addPlaneSurface([geo.addCurveLoop(loop)], tag)
    for grain, tags in sorted(shells.items()):
        geo.addVolume([geo.addSurfaceLoop(tags)], grain)
    geo.synchronize()
    transform = np.eye(4)
    for slave, master, delta in pairs:
        transform[:3, 3] = delta
        sdk.mesh.setPeriodic(2, [slave], [master], transform.ravel())
    sdk.mesh.generate(3)
    return pairs


def _extract(mesh, model, pairs):
    """Read linear tetrahedra and periodic links directly from the SDK.

    Parameters
    ----------
    mesh : object
        Meshed Gmsh model's mesh API.
    model : TetRVE
        Original grain IDs, domain and phase data.
    pairs : list
        Slave and master surface tags and translations.

    Returns
    -------
    tuple
        Points, compact tetrahedra, grain IDs, master rows and image shifts.
    """
    if list(mesh.getElementTypes(3)) != [4]:
        raise ValueError('Expected only linear four-node tetrahedra')
    blocks = []
    labels = []
    for grain in sorted(model.phases):
        _, nodes = mesh.getElementsByType(4, int(grain))
        blocks.append(nodes.reshape(-1, 4))
        labels.append(np.full(len(blocks[-1]), grain, dtype=np.int64))
    tags, inverse = np.unique(np.concatenate(blocks), return_inverse=True)
    node_ids, xyz, _ = mesh.getNodes()
    order = np.argsort(node_ids)
    rows = order[np.searchsorted(node_ids[order], tags)]
    points = xyz.reshape(-1, 3)[rows]
    master = shifts = None
    if model.domain.periodic:
        links = []
        for slave, expected, _ in pairs:
            parent, copies, originals, _ = mesh.getPeriodicNodes(2, slave)
            if parent != expected or not len(copies):
                raise ValueError('Missing periodic surface correspondence')
            links.append(np.column_stack((copies, originals)))
        if not links:
            raise ValueError('Missing periodic surface pairs')
        linked = np.concatenate(links)
        indices = np.searchsorted(tags, linked)
        if np.any(indices >= len(tags)) or not np.array_equal(tags[indices], linked):
            raise ValueError('Periodic link outside the volume mesh')
        master, shifts = _node_map(indices, points, model.domain)
    return points, inverse.reshape(-1, 4), np.concatenate(labels), master, shifts


def refine(model, mesh_size=None):
    """Remesh the grain shells in Gmsh and return a new tetrahedral RVE.

    Parameters
    ----------
    model : TetRVE
        Generated or reloaded RVE with one closed shell per grain.
    mesh_size : float, optional
        Target edge length in domain units, applied to interfaces and
        interiors. Defaults to one quarter of the cube root of the mean
        grain volume. A smaller value generally produces more elements.

    Returns
    -------
    TetRVE
        Remeshed grains with the original IDs, phases and any assigned
        orientations. Periodic node classes are rebuilt for the new mesh.
        The input is unchanged. The previous Gmsh model is reselected.

    Raises
    ------
    ImportError
        If the optional Gmsh Python package is missing.
    RuntimeError
        If the Gmsh SDK cannot generate the mesh.
    ValueError
        If the size is invalid or the new mesh fails the import checks.

    Notes
    -----
    Gmsh regenerates linear tetrahedra from the piecewise planar grain
    boundaries. Interior anchors and the morph trajectory are discarded.
    The optional SDK runs in memory. Calls are serialized because Gmsh
    shares model selection and options across the Python process. Avoid
    other concurrent Gmsh operations while refinement is running.
    """
    if not isinstance(model, TetRVE):
        raise TypeError('Gmsh refinement requires a TetRVE')
    size = _check_size(model, mesh_size)
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise ImportError("Refinement requires the Gmsh SDK. Install with "
                          "pip install 'kanapy[gmsh]' or pip install gmsh.") from exc
    try:
        with _sdk_model(gmsh, size) as sdk:
            pairs = _generate(sdk, model, size)
            points, tets, labels, master, shifts = _extract(sdk.mesh, model, pairs)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f'Gmsh refinement failed: {exc}') from exc
    return _reconstruct(points, tets, labels, model.domain, model.phases,
                        model.orientations, master, shifts, model)
