"""Read linear, grain-labelled ASCII Gmsh meshes without a running Gmsh session."""
from copy import deepcopy
from pathlib import Path
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .._contracts import Domain, OrientationAssignment
from .model import TetRVE


def _sections(path):
    """Read the mesh sections relevant to Kanapy.

    Parameters
    ----------
    path : Path
        ASCII MSH file.

    Returns
    -------
    dict
        Section name to data lines, without the delimiters.
    """
    sections = {}
    with path.open(encoding='ascii') as stream:
        for line in stream:
            name = line.strip()
            if not name:
                continue
            if name in sections or not name.startswith('$'):
                raise ValueError(f'Unexpected Gmsh section {name}')
            rows = []
            for row in stream:
                if row.strip() == '$End' + name[1:]:
                    break
                if row.strip():
                    rows.append(row)
            else:
                raise ValueError(f'Unterminated Gmsh section {name}')
            if name in ('$MeshFormat', '$PhysicalNames', '$Entities', '$Nodes',
                        '$Elements', '$Periodic'):
                sections[name] = rows
    return sections


def _read4(data):
    """Resolve MSH 4.1/4.2 volume entities to physical grain tags.

    Parameters
    ----------
    data : dict
        ASCII mesh sections.

    Returns
    -------
    tuple
        Node coordinates by tag and tetrahedra prefixed with physical tags.
    """
    entities = data['$Entities']
    counts = list(map(int, entities[0].split()))
    volumes = {}
    for row in entities[1+sum(counts[:3]):]:
        fields = row.split()
        if int(fields[7]) != 1:
            raise ValueError('Expected one physical grain per volume')
        volumes[int(fields[0])] = int(fields[8])

    tokens = iter(word for line in data['$Nodes'] for word in line.split())
    blocks, count, _, _ = [int(next(tokens)) for _ in range(4)]
    points = {}
    for _ in range(blocks):
        dim, _, parametric, n = [int(next(tokens)) for _ in range(4)]
        tags = [int(next(tokens)) for _ in range(n)]
        for tag in tags:
            points[tag] = [float(next(tokens)) for _ in range(3)]
            for _ in range(dim*parametric):
                next(tokens)
    if len(points) != count:
        raise ValueError('Inconsistent Gmsh node count')
    elements = iter(data['$Elements'])
    cells = []
    blocks, count, _, _ = map(int, next(elements).split())
    for _ in range(blocks):
        dim, entity, kind, n = map(int, next(elements).split())
        count -= n
        if dim == 3 and kind != 4:
            raise ValueError('Only linear four-node tetrahedra are supported')
        for _ in range(n):
            line = next(elements)
            if dim == 3:
                cells.append([volumes[entity], *map(int, line.split()[1:])])
    if count or next(elements, None) is not None:
        raise ValueError('Inconsistent Gmsh element count')
    return points, cells


def _read22(data):
    """Read MSH 2.2 tetrahedra with physical tags on individual elements.

    Parameters
    ----------
    data : dict
        ASCII mesh sections.

    Returns
    -------
    tuple
        Node coordinates by tag and tetrahedra prefixed with physical tags.
    """
    points = {}
    for line in data['$Nodes'][1:]:
        tag, x, y, z = line.split()
        points[int(tag)] = list(map(float, (x, y, z)))
    if len(points) != int(data['$Nodes'][0]):
        raise ValueError('Inconsistent Gmsh node count')
    cells = []
    if len(data['$Elements']) != 1+int(data['$Elements'][0]):
        raise ValueError('Inconsistent Gmsh element count')
    for line in data['$Elements'][1:]:
        _, kind, n, *values = map(int, line.split())
        if kind in (1, 2, 3, 15):
            continue
        if kind != 4 or n < 1:
            raise ValueError('Expected tagged linear four-node tetrahedra')
        cells.append([values[0], *values[n:]])
    return points, cells


def _correspondence(rows, index, points, domain):
    """Collapse all translated node links, including intersecting periodic seams.

    Parameters
    ----------
    rows : list
        MSH 4.1/4.2 periodic link records.
    index : dict
        Original node tags mapped to compact mesh rows.
    points : ndarray
        Physical node coordinates.
    domain : Domain
        Repeat lengths used to validate integer translations.

    Returns
    -------
    tuple
        Direct master rows and integer shifts for every physical node.
    """
    if not rows:
        raise ValueError('Periodic models require MSH 4.1/4.2 with periodic node links')
    tokens = iter(word for line in rows for word in line.split())
    links = []
    for _ in range(int(next(tokens))):
        for _ in range(3):  # Dimension and two entity tags
            next(tokens)
        for _ in range(int(next(tokens))):  # Affine transformation
            next(tokens)
        for _ in range(int(next(tokens))):
            a, b = int(next(tokens)), int(next(tokens))
            if a in index or b in index:
                links.append((index[a], index[b]))
    return _node_map(np.asarray(links), points, domain)


def _node_map(links, points, domain):
    """Combine periodic links into direct master mappings at intersecting seams.

    Parameters
    ----------
    links : ndarray
        Pairs of corresponding node rows in the compact mesh.
    points : ndarray
        Physical node coordinates.
    domain : Domain
        Repeat cell defining the lattice translations.

    Returns
    -------
    tuple
        Master rows and integer image shifts for all nodes.
    """
    if not len(links):
        raise ValueError('Missing periodic node pairs')
    n = len(points)
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    roots = np.full(count, n)
    np.minimum.at(roots, labels, np.arange(n))
    master = roots[labels]
    shifts = np.rint((points-points[master])/domain.size).astype(int)
    if np.any((master != np.arange(n)) & ~shifts.any(axis=1)):
        raise ValueError('Coincident periodic copies')
    return master, shifts


def read_gmsh(path, *, source=None, domain=None, orientations=None):
    """Reconstruct a TetRVE from a Kanapy-labelled Gmsh volume mesh.

    Parameters
    ----------
    path : str or pathlib.Path
        ASCII MSH 4.1/4.2 file or nonperiodic ASCII MSH 2.2 file with linear tets.
    source : TetRVE, optional
        Original model or reloaded archive. Supplies the domain, time,
        orientations and metadata. Grain IDs, phases and moments are checked.
    domain : Domain, optional
        Original domain including origin, units and periodicity when no
        source is supplied.
    orientations : OrientationAssignment, optional
        Grain-indexed Bunge angles if the source has none. Gmsh physical
        groups carry grain and phase IDs but no Euler angles.

    Returns
    -------
    TetRVE
        Independent model using only nodes referenced by tetrahedra. The
        original model is unchanged. The new model has no morph trajectory.
    """
    if source is not None:
        if not isinstance(source, TetRVE) or domain is not None:
            raise TypeError('Supply a TetRVE source or an explicit domain')
        domain = source.domain
        if source.orientations is not None:
            if orientations is not None:
                raise ValueError('Orientations already supplied by source')
            orientations = source.orientations
    if not isinstance(domain, Domain):
        raise TypeError('Supply source or domain for Gmsh import')
    try:
        sections = _sections(Path(path))
        version, binary, _ = sections['$MeshFormat'][0].split()
        if binary != '0' or version not in ('2.2', '4.1', '4.2'):
            raise ValueError('Expected ASCII MSH 4.1/4.2 or 2.2')
        phases = {}
        for line in sections['$PhysicalNames'][1:]:
            dim, tag, name = line.split(maxsplit=2)
            if dim != '3':
                continue
            match = re.fullmatch(r'"Grain_(\d+)_Phase_(\d+)"', name.strip())
            if not match or int(match[1]) != int(tag) or int(tag) in phases:
                raise ValueError('Inconsistent Gmsh physical grain name or tag')
            phases[int(tag)] = int(match[2])
        nodes, cells = (_read4 if version != '2.2' else _read22)(sections)
        if not cells:
            raise ValueError('No tetrahedra in Gmsh mesh')
        cells = np.asarray(cells, dtype=np.int64)
        if cells.shape[1] != 5:
            raise ValueError('Expected four nodes per tetrahedron')
        tags, inverse = np.unique(cells[:, 1:], return_inverse=True)
        points = np.array([nodes[tag] for tag in tags])
        master = shifts = None
        if domain.periodic:
            if version == '2.2':
                raise ValueError('Periodic import requires MSH 4.1/4.2')
            master, shifts = _correspondence(sections.get('$Periodic'),
                                             dict(zip(tags, range(len(tags)))), points, domain)
        elif '$Periodic' in sections and int(sections['$Periodic'][0]):
            raise ValueError('Periodic links conflict with nonperiodic domain')
    except UnicodeDecodeError as exc:
        raise ValueError('Expected ASCII Gmsh mesh') from exc
    except (KeyError, IndexError, StopIteration) as exc:
        raise ValueError(f'Missing Gmsh section, tag or record: {exc}') from exc

    return _reconstruct(points, inverse.reshape(-1, 4), cells[:, 0], domain, phases,
                        orientations, master, shifts, source)


def _reconstruct(points, tets, labels, domain, phases, orientations, master, shifts, source):
    """Validate a remeshed grain complex and restore the original assignments.

    Parameters
    ----------
    points : ndarray
        Coordinates in the physical patch.
    tets : ndarray
        Compact four-node tetrahedron connectivity.
    labels : ndarray
        Grain ID for each element.
    domain : Domain
        Original RVE domain.
    phases : dict
        Phase ID for each grain.
    orientations : OrientationAssignment or None
        Grain-indexed Bunge angles.
    master : ndarray or None
        Direct master node rows for periodic models.
    shifts : ndarray or None
        Lattice translations from masters to their copies.
    source : TetRVE or None
        Reference for grain geometry, time and metadata.

    Returns
    -------
    TetRVE
        Validated model with independent mesh arrays and copied assignments.
    """
    if source is not None and phases != source.phases:
        raise ValueError('Grain IDs or phases differ from the source')
    if orientations is not None:
        orientations = OrientationAssignment(orientations.ids, orientations.phase_ids,
                                             orientations.euler, unit=orientations.unit)
    model = TetRVE(points, tets, labels, domain, phases,
                   orientations, master=master, shifts=shifts,
                   time=source.time if source is not None else None,
                   metadata=deepcopy(source.metadata) if source is not None else {})
    if domain.periodic:
        model.contacts()  # Reject missing links and unmatched seam triangles.
    else:
        faces, _ = model.surface_faces(phases)
        local = faces-domain.origin
        tol = max(domain.size)*1.e-10
        on_wall = (np.all(abs(local) < tol, axis=1) |
                   np.all(abs(local-domain.size) < tol, axis=1))
        if not np.all(on_wall.any(axis=1)):
            raise ValueError('Unmatched interior faces or incorrect domain')
    if source is not None:
        before, after = source.grain_table(), model.grain_table()
        if (not np.allclose(before.volumes, after.volumes, rtol=1.e-7, atol=0)
                or not np.allclose(before.centroids, after.centroids,
                                   rtol=0, atol=max(domain.size)*1.e-8)):
            raise ValueError('Grain volumes or centroids differ from the source')
    return model
