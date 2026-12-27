"""Small-strain Abaqus/Standard decks for conforming GB star tetrahedra."""
from pathlib import Path

import numpy as np

from .gb_morphing import star_tets


def _periodic_pairs(mesh):
    """Check that the node map gives direct, nonzero lattice translations."""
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
                 young=210000., poisson=.3):
    """Write a C3D4 Abaqus/Standard .inp file and return its Path.

    Supply result.anchors for a morphed mesh. Coordinates retain input units.
    The homogeneous isotropic material is an example, with Young's modulus
    specified in the desired stress units. GRAIN<id>_SET labels each grain.

    The static step prescribes a 3x3 displacement gradient H (default Hxx
    of 0.001 with all other entries zero, i.e. constrained transverse strain).
    For periodic meshes the three control nodes JUMP_X, JUMP_Y, JUMP_Z carry
    the columns of H times the respective periods. Each translated copy has
    u_copy - u_master = H @ (x_copy - x_master). Fixing the first grain anchor
    removes the remaining translation. For a nonperiodic mesh the step applies
    u = H @ x directly to the outer surface instead.
    """
    path = Path(path)
    if path.suffix.lower() != '.inp':
        raise ValueError('Specify a .inp output file')
    H = np.diag([.001, 0., 0.]) if macro_gradient is None else np.asarray(macro_gradient, float)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError('macro_gradient must be a finite 3x3 displacement gradient')
    if not np.isfinite(young) or young <= 0 or not -1 < poisson < .5:
        raise ValueError('Expected young > 0 and -1 < poisson < 0.5')
    periodic = mesh.periodic is not None
    if periodic:
        pairs = _periodic_pairs(mesh)
    points, tets, labels = star_tets(mesh, anchors)
    if periodic:
        controls = len(points) + np.arange(1, 4)
        prescribed = np.diag(mesh.box_size) @ H.T
    else:
        surface = mesh.surface
        outer = np.unique(surface.triangles[surface.boundary_ids > 0])
        controls = outer + 1
        prescribed = points[outer] @ H.T

    with path.open('w', encoding='ascii') as stream:
        stream.write('*Heading\nKanapy GB morphing - small-strain elastic example\n'
                     '** Coordinates in mesh units. Example material for all grains.\n'
                     '*Node, nset=PHYSICAL\n')
        for node, (x, y, z) in enumerate(points, 1):
            stream.write(f'{node}, {x:.17G}, {y:.17G}, {z:.17G}\n')
        if periodic:
            stream.write('*Nset, nset=PIN\n'
                         f'{len(mesh.surface.points) + 1}\n')
            for axis, node, xyz in zip('XYZ', controls, np.diag(mesh.box_size)):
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
        stream.write('*Material, name=EXAMPLE\n*Elastic\n'
                     f'{young:.15G}, {poisson:.15G}\n'
                     '*Solid Section, elset=RVE, material=EXAMPLE\n,\n')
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
