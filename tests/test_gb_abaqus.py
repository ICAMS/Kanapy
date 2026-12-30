"""Audit the serialized finite-element model independently of the image map."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial import cKDTree

from kanapy.tet.gb_abaqus import write_abaqus
from kanapy.tet.gb_morphing import bcc_mesh, morph
from kanapy.analysis.grain_statistics import native_target


def _read(path):
    blocks = {}
    for line in path.read_text().upper().splitlines():
        if line.startswith('**') or not line:
            continue
        if line.startswith('*'):
            rows = []
            blocks.setdefault(line, []).append(rows)
        else:
            rows.append([field.strip() for field in line.split(',')])
    return blocks


def _mesh(blocks):
    nodes, = blocks['*NODE, NSET=PHYSICAL']
    elements, = blocks['*ELEMENT, TYPE=C3D4, ELSET=RVE']
    points = np.asarray(nodes, float)
    tets = np.asarray(elements, int)
    np.testing.assert_array_equal(points[:, 0], np.arange(1, len(points)+1))
    np.testing.assert_array_equal(tets[:, 0], np.arange(1, len(tets)+1))
    assert tets[:, 1:].min() == 1 and tets[:, 1:].max() == len(points)
    return points[:, 1:], tets[:, 1:]-1


@pytest.mark.parametrize('steps', [0, 3, 'refined'])
def test_periodic_deck_affine_patch(tmp_path, steps):
    mesh = bcc_mesh(16, 3., periodic=True, seed=None if steps == 0 else 42)
    anchors = None
    if steps == 3:
        target = native_target([.2, 0, 1.4], [.2, 0, 1.4], [1., .3])
        result = morph(mesh, target, max_steps=steps)
        assert len(result.history) > 1
        mesh, anchors = result.mesh, result.anchors

    H = np.array([[1., 2., 3.], [-4., 5., 6.], [7., -8., 9.]]) * 1e-4
    if steps == 'refined':
        import kanapy as kn
        pytest.importorskip('gmsh')
        target = native_target([.2, 0, 1.4], [.2, 0, 1.4], [1., .3])
        source = kn.tet.generate(target, domain=kn.Domain.cube(3., periodic=True),
                                 options=kn.tet.Options(n_grains=16, max_steps=3), seed=42)
        table = source.grain_table()
        angles = np.zeros((len(table.ids), 3))
        angles[0, 0] = 90.
        source.orientations = kn.OrientationAssignment(table.ids[::-1], table.phase_ids[::-1],
                                                      angles[::-1], unit='deg')
        mesh = kn.tet.refine(source)
        assert len(mesh.tets) > len(source.tets)
        np.testing.assert_array_equal(mesh.orientations.aligned(mesh.grain_table()), angles)
    path = write_abaqus(mesh, tmp_path/'rve.inp', anchors=anchors, macro_gradient=H)
    blocks = _read(path)
    points, tets = _mesh(blocks)
    if steps == 'refined':
        np.testing.assert_array_equal(tets, mesh.tets)
        np.testing.assert_allclose(points, mesh.points)
        for grain in (1, 2):
            rows, = blocks[f'*ORIENTATION, NAME=ORI_{grain}, SYSTEM=RECTANGULAR']
            expected = [0, 1, 0, -1, 0, 0] if grain == 1 else [1, 0, 0, 0, 1, 0]
            np.testing.assert_allclose(np.asarray(rows[0], float), expected, atol=1e-14)
            assert (f'*SOLID SECTION, ELSET=GRAIN{grain}_SET, MATERIAL=EXAMPLE, '
                    f'ORIENTATION=ORI_{grain}') in blocks
    volumes = np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]])/6.
    assert volumes.min() > 0 and volumes.sum() == pytest.approx(27.)
    all_elements = []
    for gid in range(1, 17):
        lines, = blocks[f'*ELSET, ELSET=GRAIN{gid}_SET']
        assert all(1 <= len(line) <= 16 for line in lines)
        if steps == 'refined':
            ids = [int(el)-1 for line in lines for el in line]
            np.testing.assert_array_equal(ids, np.flatnonzero(mesh.grain_ids == gid))
        all_elements.extend(int(el) for line in lines for el in line)
    assert sorted(all_elements) == list(range(1, len(tets)+1))

    pin = int(blocks['*NSET, NSET=PIN'][0][0][0])
    controls = [int(blocks[f'*NODE, NSET=JUMP_{axis}'][0][0][0]) for axis in 'XYZ']
    assert len(set(controls)) == 3 and min(controls) > len(points)
    boundary, = blocks['*BOUNDARY']
    assert boundary[0][:3] == ['PIN', '1', '3'] and float(boundary[0][3]) == 0.
    assert len(boundary) == 10
    u = {i+1: H @ (p-points[pin-1]) for i, p in enumerate(points)}
    for node in controls:
        u[node] = np.full(3, np.nan)
    for node, dof, last, value in boundary[1:]:
        assert int(node) in controls and dof == last
        u[int(node)][int(dof)-1] = float(value)
    np.testing.assert_allclose(np.column_stack([u[n] for n in controls]), H*3.)

    # Infer periodic classes from the written coordinates, with no access to
    # the generator's master indices or shifts. Offset before wrapping to
    # avoid ambiguous rounding of coordinates very near integer periods.
    tree = cKDTree(np.mod(points + .037, 3.), boxsize=3.)
    classes = {tuple(sorted(group)) for group in tree.query_ball_tree(tree, r=1e-9)}
    assert any(len(group) > 2 for group in classes)
    # For isotropic homogeneous elasticity an affine field has constant stress.
    # Integrate the C3D4 internal forces and eliminate the copy DOFs using
    # precisely the equations in the file. The physical residual should vanish
    # and the macro controls should carry the resultant on each periodic plane.
    young, nu = map(float, blocks['*ELASTIC'][0][0])
    sigma = young/(1+nu)*(.5*(H+H.T) + np.eye(3)*np.trace(H)*nu/(1-2*nu))
    shape = np.ones((len(tets), 4, 4))
    shape[:, :, 1:] = points[tets]
    gradients = np.linalg.inv(shape)[:, 1:, :].transpose(0, 2, 1)
    forces = np.zeros((max(controls)+1, 3))
    np.add.at(forces, tets+1, volumes[:, None, None]*(gradients @ sigma))

    dependent = {}
    assert max(int(eq[0][0]) for eq in blocks['*EQUATION']) == 5
    for equation in blocks['*EQUATION']:
        size = int(equation[0][0])
        assert all(3 <= len(line) <= 12 and len(line) % 3 == 0 for line in equation[1:])
        terms = np.asarray(sum(equation[1:], []), float).reshape(size, 3)
        copy, master = terms[:2, 0].astype(int)
        dof = int(terms[0, 1])
        assert np.all(terms[:, 1] == dof) and dof in (1, 2, 3)
        assert (copy, dof) not in dependent and copy != pin
        dependent[copy, dof] = master
        np.testing.assert_array_equal(terms[:2, 2], [1., -1.])
        assert set(terms[2:, 0]) <= set(controls)
        residual = sum(c*u[int(n)][dof-1] for n, _, c in terms)
        assert abs(residual) < 1.e-13
        for n, _, c in terms[1:]:
            forces[int(n), dof-1] -= c*forces[copy, dof-1]
        forces[copy, dof-1] = 0.
    np.testing.assert_allclose(forces[1:len(points)+1], 0., atol=1e-10)
    np.testing.assert_allclose(forces[controls], 9.*sigma.T, atol=1e-10)
    for group in classes:
        nodes = {index + 1 for index in group}
        for dof in (1, 2, 3):
            master, = (n for n in nodes if (n, dof) not in dependent)
            assert all(dependent[n, dof] == master for n in nodes - {master})
    assert len(dependent) == 3*(len(points) - len(classes))


def test_nonperiodic_deck_and_invalid_inputs(tmp_path):
    mesh = bcc_mesh(9, 3., seed=None)
    path = tmp_path/'clipped.inp'
    assert write_abaqus(mesh, path) == path
    blocks = _read(path)
    points, _ = _mesh(blocks)
    assert '*EQUATION' not in blocks
    boundary, = blocks['*BOUNDARY']
    values = {(int(node)-1, int(dof)): float(v) for node, dof, _, v in boundary}
    outer = np.flatnonzero(np.any(np.isclose(points, 0.) | np.isclose(points, 3.), axis=1))
    assert set(values) == set(product(outer, (1, 2, 3)))
    for i in outer:
        np.testing.assert_allclose([values[i, j] for j in (1, 2, 3)], [.001*points[i, 0], 0., 0.])
    for kwargs in (dict(macro_gradient=np.eye(2)), dict(young=-1.), dict(poisson=.5)):
        with pytest.raises(ValueError):
            write_abaqus(mesh, path, **kwargs)


def test_reject_incomplete_coupling(tmp_path):
    mesh = bcc_mesh(16, 3., periodic=True, seed=None)
    # Detach one copy. Its new master and shift remain locally consistent,
    # but the associated seam would be missing a constraint.
    p = mesh.periodic
    copy = np.flatnonzero(p.shifts.any(axis=1))[0]
    p.master[copy] = copy
    p.shifts[copy] = 0
    with pytest.raises(ValueError, match='periodic'):
        write_abaqus(mesh, tmp_path/'incomplete.inp')


def test_tet_cp_umat_austenite(tmp_path):
    import kanapy as kn
    from pathlib import Path

    target = native_target([.2, 0, 1.4], [.2, 0, 1.4], [1., .3])
    model = kn.generate(target, domain=kn.Domain.cube(3., periodic=True), method='tet',
                        options=kn.tet.Options(n_grains=16, max_steps=1), seed=42)
    path = tmp_path/'cp.inp'
    props = Path(__file__).resolve().parents[1]/'examples/materials/austenite_inp_22p.inc'
    with pytest.raises(ValueError, match='orientations'):
        write_abaqus(model, path, ialloy=4)
    table = model.grain_table()
    angles = np.column_stack((table.ids, table.ids*2, table.ids*3))
    model.orientations = kn.OrientationAssignment(table.ids[::-1], table.phase_ids[::-1],
                                                  angles[::-1], unit='deg')
    for properties in (None, props):
        blocks = _read(write_abaqus(model, path, ialloy=4, props_file=properties))
        n = 30 if properties else 4
        headers = blocks[f'*USER MATERIAL, CONSTANTS={n}']
        assert len(headers) == len(table.ids)
        assert '*ELASTIC' not in blocks and not any(k.startswith('*ORIENTATION') for k in blocks)
        assert '*EQUATION' in blocks
        for grain, angle, lines in zip(table.ids, angles, headers):
            assert f'*SOLID SECTION, ELSET=GRAIN{grain}_SET, MATERIAL=GRAIN{grain}_MAT' in blocks
            values = np.array([v for row in lines for v in row], float)
            assert len(values) == n
            np.testing.assert_allclose(values[:4], [4, *np.deg2rad(angle)])
            if properties:
                np.testing.assert_allclose(values[4:13], [0, 0, 0, 0, 225, 49, 256500, 111100, 77200])
