"""Small-strain Abaqus/Standard decks for conforming linear tetrahedra."""
from pathlib import Path

import numpy as np

from .model import TetRVE


def _periodic_pairs(mesh):
    """Check that the node map gives direct, nonzero lattice translations.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.

    Returns
    -------
    tuple
        Copy indices, master node indices and integer cell translations.
    """
    x = mesh.surface.points
    master = np.asarray(mesh.periodic.master)
    shifts = np.asarray(mesh.periodic.shifts)
    if (master.shape != (len(x),) or master.dtype.kind not in 'iu'
            or np.any(master < 0) or np.any(master >= len(x))
            or not np.array_equal(master[master], master)
            or shifts.shape != x.shape or shifts.dtype.kind not in 'iu'):
        raise ValueError('Invalid periodic node map')
    copies = np.flatnonzero(master != np.arange(len(x)))
    if (not np.array_equal(copies, np.flatnonzero(shifts.any(axis=1)))
            or not np.array_equal(master[mesh.surface.triangles],
                                  master[mesh.periodic.opposite[:, ::-1]])
            or np.linalg.matrix_rank(shifts.astype(float)) != 3):
        raise ValueError('Expected consistent periodic translations spanning three axes')
    return copies, master, shifts


def _write_equations(stream, pairs, controls):
    # Abaqus/Standard eliminates the first DOF. No copy may appear on the
    # right hand side of another equation, even where several seams meet.
    """Write displacement coupling equations for periodic node copies.

    Parameters
    ----------
    stream : object
        Open text stream for the Abaqus deck.
    pairs : tuple
        Copy indices, master mapping and lattice shifts.
    controls : array_like
        Abaqus control node numbers for the three cell translations.

    Returns
    -------
    None
        Writes periodic coupling equations to the supplied stream.
    """
    copies, master, shifts = pairs
    for copy in copies:
        jump = [(node, -int(n)) for node, n in zip(controls, shifts[copy]) if n]
        terms = [(copy + 1, 1), (master[copy] + 1, -1), *jump]
        for dof in (1, 2, 3):
            stream.write(f'*Equation\n{len(terms)}\n')
            for i in range(0, len(terms), 4):
                stream.write(', '.join(f'{node}, {dof}, {coeff}.'
                                       for node, coeff in terms[i:i+4]) + '\n')


def write_abaqus(mesh, path, *, anchors=None, macro_gradient=None,
                 young=210000., poisson=.3, ialloy=None, props_file=None, nsdv=360):
    """Write a C3D4 Abaqus/Standard .inp file and return its Path.

    Pass a TetRVE to preserve its tetrahedra and any grain orientations.
    Supply result.anchors only for a morphed surface mesh. Coordinates
    retain input units.
    The homogeneous isotropic material is an example, with Young's modulus
    specified in the desired stress units. GRAIN<id>_SET labels each grain.

    The static step prescribes a 3x3 displacement gradient H (default Hxx
    of 0.001 with all other entries zero, i.e. constrained transverse strain).
    For periodic meshes the three control nodes JUMP_X, JUMP_Y, JUMP_Z carry
    the columns of H times the respective periods. Each translated copy has
    u_copy - u_master = H @ (x_copy - x_master). Fixing one independent node
    removes the remaining translation. For a nonperiodic mesh the step applies
    u = H @ x directly to the outer surface instead.

    Parameters
    ----------
    mesh : TetRVE or VoronoiSurfaceMesh
        Native tetrahedra or a grain surface to fill with star tetrahedra.
    path : str or pathlib.Path
        Destination file path.
    anchors : ndarray, optional
        Interior star points in grain order.
    macro_gradient : array_like, optional
        Prescribed three by three macroscopic displacement gradient.
    young : float, optional
        Young's modulus in the chosen stress units.
    poisson : float, optional
        Poisson ratio of the reference material.
    ialloy : int, optional
        ICAMS CP-UMAT alloy selector for an oriented single-phase TetRVE
        (4 for austenite). Replaces the isotropic material. Grain Bunge
        angles are passed in radians as UMAT constants in the specimen frame.
    props_file : path-like, optional
        Numeric comma-separated CP-UMAT properties to embed after the
        eight-value header. Omit for the four-constant built-in alloy form.
    nsdv : int, optional
        Number of state variables allocated per integration point for CP-UMAT.

    Returns
    -------
    Path
        Written Abaqus input deck.
    """
    path = Path(path)
    if path.suffix.lower() != '.inp':
        raise ValueError('Specify a .inp output file')
    H = np.diag([.001, 0., 0.]) if macro_gradient is None else np.asarray(macro_gradient, float)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError('macro_gradient must be a finite 3x3 displacement gradient')
    if not np.isfinite(young) or young <= 0 or not -1 < poisson < .5:
        raise ValueError('Expected young > 0 and -1 < poisson < 0.5')
    axes = cp_angles = None
    if props_file is not None and ialloy is None:
        raise ValueError('props_file requires ialloy')
    if ialloy is not None:
        if not isinstance(mesh, TetRVE) or mesh.orientations is None:
            raise ValueError('CP-UMAT requires a TetRVE with orientations')
        if len(set(mesh.phases.values())) != 1:
            raise ValueError('A single alloy requires a single-phase TetRVE')
        if (type(ialloy) is not int or ialloy < 0 or type(nsdv) is not int or nsdv < 1):
            raise ValueError('Expected nonnegative integer ialloy and positive integer nsdv')
        properties = []
        if props_file is not None:
            for line in Path(props_file).read_text(encoding='utf-8-sig').splitlines():
                line = line.strip()
                if line and not line.startswith('**'):
                    properties.extend(float(v.replace('D', 'E').replace('d', 'e'))
                                      for v in line.rstrip(',').split(','))
            if not properties or not np.isfinite(properties).all():
                raise ValueError('Expected finite numeric CP-UMAT properties')
    if isinstance(mesh, TetRVE):
        if anchors is not None:
            raise ValueError('TetRVE already has volume connectivity, omit anchors')
        points, tets, labels = mesh.points, mesh.tets, mesh.grain_ids
        periodic = mesh.domain.periodic
        box_size = mesh.domain.size
        if mesh.orientations is not None:
            from scipy.spatial.transform import Rotation
            table = mesh.grain_table()
            angles = mesh.orientations.aligned(table)
            if mesh.orientations.unit == 'deg':
                angles = np.deg2rad(angles)
            if ialloy is not None:
                # The UMAT applies the rotation internally, so omit *Orientation.
                cp_angles = dict(zip(table.ids, angles))
            else:
                rotations = Rotation.from_euler('ZXZ', angles)
                axes = dict(zip(table.ids, rotations.as_matrix().transpose(0, 2, 1)))
        if periodic:
            mesh.contacts()
            copies = np.flatnonzero(mesh.master != np.arange(len(points)))
            if np.linalg.matrix_rank(mesh.shifts.astype(float)) != 3:
                raise ValueError('Expected periodic translations spanning three axes')
            pairs = copies, mesh.master, mesh.shifts
            pin = np.flatnonzero(mesh.master == np.arange(len(points)))[0] + 1
        else:
            triangles, _ = mesh._faces()
            _, first, counts = np.unique(np.sort(triangles, axis=1), axis=0,
                                         return_index=True, return_counts=True)
            outer = np.unique(triangles[first[counts == 1]])
    else:
        from .gb_morphing import star_tets
        periodic = mesh.periodic is not None
        box_size = mesh.box_size
        if periodic:
            pairs = _periodic_pairs(mesh)
            pin = len(mesh.surface.points) + 1
        else:
            surface = mesh.surface
            outer = np.unique(surface.triangles[surface.boundary_ids > 0])
        points, tets, labels = star_tets(mesh, anchors)
    if periodic:
        controls = len(points) + np.arange(1, 4)
        prescribed = np.diag(box_size) @ H.T
    else:
        controls = outer + 1
        prescribed = points[outer] @ H.T

    with path.open('w', encoding='ascii') as stream:
        if cp_angles is not None:
            stream.write(f'*Heading\nKanapy ICAMS CP-UMAT alloy {ialloy} - coordinates in mesh units\n')
        else:
            stream.write('*Heading\nKanapy GB morphing - small-strain elastic example\n'
                         '** Coordinates in mesh units. Example material for all grains.\n')
        stream.write('*Node, nset=PHYSICAL\n')
        for node, (x, y, z) in enumerate(points, 1):
            stream.write(f'{node}, {x:.17G}, {y:.17G}, {z:.17G}\n')
        if periodic:
            stream.write('*Nset, nset=PIN\n'
                         f'{pin}\n')
            for axis, node, xyz in zip('XYZ', controls, np.diag(box_size)):
                stream.write(f'*Node, nset=JUMP_{axis}\n{node}, '
                             + ', '.join(f'{v:.17G}' for v in xyz) + '\n')
        stream.write('*Element, type=C3D4, elset=RVE\n')
        for element, (a, b, c, d) in enumerate(tets + 1, 1):
            stream.write(f'{element}, {a}, {b}, {c}, {d}\n')
        order = np.argsort(labels, kind='stable')
        for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
            stream.write(f'*Elset, elset=GRAIN{labels[group[0]]}_SET\n')
            for i in range(0, len(group), 16):
                stream.write(', '.join(map(str, group[i:i+16] + 1)) + '\n')
        if axes is not None:
            for grain, basis in axes.items():
                stream.write(f'*Orientation, name=ORI_{grain}, system=RECTANGULAR\n')
                stream.write(', '.join(f'{v:.16G}' for v in basis[:2].ravel()) + '\n')
        if cp_angles is not None:
            for grain, angles in cp_angles.items():
                constants = [float(ialloy), *angles]
                if properties:
                    constants.extend([0., 0., 0., 0., *properties])
                stream.write(f'*Material, name=GRAIN{grain}_MAT\n*Depvar\n{nsdv}\n'
                             f'*User Material, constants={len(constants)}\n')
                for i in range(0, len(constants), 8):
                    stream.write(', '.join(f'{v:.16G}' for v in constants[i:i+8]) + '\n')
            for grain in cp_angles:
                stream.write(f'*Solid Section, elset=GRAIN{grain}_SET, material=GRAIN{grain}_MAT\n,\n')
        else:
            stream.write('*Material, name=EXAMPLE\n*Elastic\n'
                         f'{young:.15G}, {poisson:.15G}\n')
        if axes is None and cp_angles is None:
            stream.write('*Solid Section, elset=RVE, material=EXAMPLE\n,\n')
        elif axes is not None:
            for grain in axes:
                stream.write(f'*Solid Section, elset=GRAIN{grain}_SET, material=EXAMPLE, '
                             f'orientation=ORI_{grain}\n,\n')
        if periodic:
            stream.write('** u(copy) - u(master) = sum(n_j * u(JUMP_j))\n')
            _write_equations(stream, pairs, controls)
        stream.write('*Step, name=MACRO, nlgeom=NO\n*Static\n1., 1.\n*Boundary\n')
        if periodic:
            stream.write('PIN, 1, 3, 0.\n')
        for node, values in zip(controls, prescribed):
            for dof, value in enumerate(values, 1):
                stream.write(f'{node}, {dof}, {dof}, {value:.17G}\n')
        stream.write('*Output, field\n*Node Output\nU, RF\n'
                     '*Element Output\nS, E\n*End Step\n')
    return path
