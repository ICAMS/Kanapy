"""Gmsh exports from archived models and optional mesher round trips."""
from collections import Counter
from pathlib import Path
import re

import numpy as np
import pytest

import kanapy as kn


def _sample(periodic=False):
    target = kn.analysis.native_target([.15, 0, 1.4], [.2, 0, 1.5], [1., .3])
    return kn.generate(target, domain=kn.Domain.cube(3., origin=(-1, 5, 8), periodic=periodic),
                       method='tet', options=kn.tet.Options(n_grains=16, max_steps=2),
                       seed=51)


def test_native_msh(tmp_path):
    model = _sample()
    model = kn.tet.load(model.save(tmp_path/'model.npz'))
    path = kn.export(model, tmp_path/'direct.msh')
    lines = path.read_text().splitlines()
    assert lines[1] == '2.2 0 8'
    assert '3 1 "Grain_1_Phase_0"' in lines
    nodes = np.loadtxt(lines[lines.index('$Nodes')+2:lines.index('$EndNodes')])
    elements = np.loadtxt(lines[lines.index('$Elements')+2:lines.index('$EndElements')], int)
    np.testing.assert_array_equal(nodes[:, 1:], model.points)
    np.testing.assert_array_equal(elements[:, 3], model.grain_ids)
    np.testing.assert_array_equal(elements[:, 5:], model.tets+1)
    with pytest.raises(TypeError, match='TetRVE'):
        kn.export(object(), path)
    with pytest.raises(ValueError, match='mesh_size'):
        kn.export(model, path, mesh_size=1.)
    for size in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match='mesh_size'):
            kn.export(model, tmp_path/'bad.geo', mesh_size=size)


@pytest.mark.parametrize('periodic', [False, True])
def test_shared_surfaces(tmp_path, periodic):
    model = _sample(periodic)
    path = kn.tet.write_gmsh(model, tmp_path/'grains.geo', mesh_size=.25)
    text = path.read_text()
    assert 'h = {0.25,' in text
    assert text.count('Physical Volume(') == len(model.phases)
    loops = re.findall(r'Surface Loop\(\d+\) = \{([^}]+)\}', text)
    tags = Counter(int(i) for loop in loops for i in loop.split(','))
    assert set(abs(i) for i in tags) == set(range(1, text.count('Plane Surface(')+1))
    assert max(tags.values()) == 1
    assert all(-i in tags for i in tags if i < 0)
    outer, _ = model.surface_faces(model.phases)
    assert sum(-i not in tags for i in tags) == len(outer)
    assert text.count('Periodic Surface {') == (len(outer)//2 if periodic else 0)
    if periodic:
        with pytest.warns(UserWarning, match='without periodic'):
            kn.export(model, tmp_path/'patch.msh')


@pytest.mark.parametrize('periodic', [False, True])
def test_gmsh_round_trip(tmp_path, periodic):
    gmsh = pytest.importorskip('gmsh')
    model = _sample(periodic)
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        if not periodic:
            gmsh.open(str(kn.export(model, tmp_path/'input.msh')))
            gmsh.model.mesh.refine()
            assert len(gmsh.model.mesh.getElementsByType(4)[0]) == 8*len(model.tets)
            gmsh.write(str(tmp_path/'subdivided.msh'))
            split = kn.tet.read_gmsh(tmp_path/'subdivided.msh', source=model)
            assert len(split.tets) == 8*len(model.tets)
            gmsh.clear()
        path = kn.export(model, tmp_path/'model.geo')
        gmsh.open(str(path))
        gmsh.model.mesh.generate(3)
        output = str(tmp_path/'refined.msh')
        gmsh.write(output)
        refined = kn.tet.read_gmsh(output, source=model)
        assert refined.phases == model.phases
        assert refined.result is None
        np.testing.assert_allclose(refined.grain_table().covariances,
                                   model.grain_table().covariances, atol=1e-10)
        if periodic:
            missing = tmp_path/'missing.msh'
            missing.write_text(Path(output).read_text().split('$Periodic')[0])
            with pytest.raises(ValueError, match='periodic node links'):
                kn.tet.read_gmsh(missing, source=model)
        else:
            deck = kn.tet.write_abaqus(refined, tmp_path/'fine.inp').read_text()
            assert '*Equation' not in deck
            coords = refined.points-model.domain.origin
            wall = np.any(np.isclose(coords, 0.) | np.isclose(coords, 3.), axis=1)
            bc = deck.split('*Boundary\n')[1].split('*Output')[0].splitlines()
            assert len(bc) == 3*wall.sum()
            assert {int(line.split(',')[0])-1 for line in bc} == set(np.flatnonzero(wall))
        gmsh.clear()
        gmsh.open(output)
        mesh = gmsh.model.mesh
        table = model.grain_table()
        assert {tag for _, tag in gmsh.model.getPhysicalGroups(3)} == set(table.ids)
        tags = mesh.getElementsByType(4)[0]
        assert len(tags) > len(model.tets)
        assert np.min(mesh.getElementQualities(tags, 'minDetJac')) > 0
        for g, volume in zip(table.ids, table.volumes):
            ids = mesh.getElementsByType(4, int(g))[0]
            assert mesh.getElementQualities(ids, 'volume').sum() == pytest.approx(volume)
        if periodic:
            n, xyz, _ = mesh.getNodes()
            coords = np.empty((int(max(n))+1, 3))
            coords[n] = xyz.reshape(-1, 3)
            matched = 0
            for _, tag in gmsh.model.getEntities(2):
                _, slave, master, transform = mesh.getPeriodicNodes(2, tag)
                if len(transform):
                    matched += 1
                    assert len(slave) >= 3
                    delta = transform.reshape(4, 4)[:3, 3]
                    np.testing.assert_allclose(coords[slave], coords[master]+delta, atol=1e-8)
            assert matched == path.read_text().count('Periodic Surface {')
    finally:
        gmsh.finalize()


def test_msh22_import_archive_and_phase_checks(tmp_path):
    model = _sample()
    table = model.grain_table()
    angles = np.random.default_rng(42).random((len(table.ids), 3))
    model.orientations = kn.OrientationAssignment(table.ids, table.phase_ids, angles)
    source = kn.tet.load(model.save(tmp_path/'coarse.npz'))
    path = kn.export(model, tmp_path/'native.msh')
    imported = kn.tet.read_gmsh(path, source=source)
    np.testing.assert_array_equal(imported.points, model.points)
    np.testing.assert_array_equal(imported.tets, model.tets)
    np.testing.assert_array_equal(imported.grain_ids, model.grain_ids)
    np.testing.assert_array_equal(imported.orientations.euler, angles)
    assert not imported.orientations.euler.flags.writeable
    assert imported.time == source.time and imported.metadata == source.metadata
    with pytest.raises(TypeError, match='domain'):
        kn.tet.read_gmsh(path)
    path.write_text(path.read_text().replace('Grain_1_Phase_0', 'Grain_1_Phase_2'))
    with pytest.raises(ValueError, match='phases'):
        kn.tet.read_gmsh(path, source=source)


def test_periodic_msh41_sparse_tags_and_chained_links(tmp_path):
    # A cube with one periodic equivalence class, arbitrary node and volume tags.
    path = tmp_path/'cube.msh'
    path.write_text("""$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
1
3 19 "Grain_19_Phase_2"
$EndPhysicalNames
$Entities
0 0 0 1
400 0 0 0 1 1 1 1 19 0
$EndEntities
$Nodes
1 8 10 80
3 400 0 8
10 20 30 40 50 60 70 80
0 0 0
1 0 0
1 1 0
0 1 0
0 0 1
1 0 1
1 1 1
0 1 1
$EndNodes
$Elements
1 6 1 6
3 400 4 6
1 10 20 30 70
2 10 30 40 70
3 10 40 80 70
4 10 80 50 70
5 10 50 60 70
6 10 60 20 70
$EndElements
$Periodic
3
2 2 1
0
4
20 10
30 40
60 50
70 80
2 4 3
0
4
40 10
30 20
80 50
70 60
2 6 5
0
4
50 10
60 20
70 30
80 40
$EndPeriodic
""")
    domain = kn.Domain.cube(1., periodic=True)
    orientation = kn.OrientationAssignment([19], [2], [[0., np.pi/2, 0.]])
    model = kn.tet.read_gmsh(path, domain=domain, orientations=orientation)
    assert model.phases == {19: 2}
    np.testing.assert_array_equal(model.master, np.zeros(8))
    np.testing.assert_array_equal(model.shifts, model.points)
    deck = kn.tet.write_abaqus(model, tmp_path/'cube.inp').read_text()
    assert deck.count('*Equation') == 21
    assert 'orientation=ORI_19' in deck
    with pytest.raises(ValueError, match='nonperiodic'):
        kn.tet.read_gmsh(path, domain=kn.Domain.cube(1., periodic=False))
    path.write_text(path.read_text().replace('3 400 4 6', '3 400 11 6'))
    with pytest.raises(ValueError, match='linear'):
        kn.tet.read_gmsh(path, domain=domain)


def test_refine_optional_dependency(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, 'gmsh', None)
    model = _sample()
    with pytest.raises(ImportError, match=r'kanapy\[gmsh\]'):
        kn.tet.refine(model)
    with pytest.raises(TypeError, match='TetRVE'):
        kn.tet.refine(object())
    assert kn.export(model, tmp_path/'standalone.geo').exists()


@pytest.mark.parametrize('active', [False, True])
def test_refine_sdk_failure_cleanup(monkeypatch, active):
    gmsh = pytest.importorskip('gmsh')
    model = _sample()

    def fail(dim):
        assert dim == 3
        assert gmsh.model.getCurrent().startswith('kanapy_')
        raise Exception('failed meshing a volume')

    monkeypatch.setattr(gmsh.model.mesh, 'generate', fail)
    if active:
        gmsh.initialize()
        gmsh.model.add('existing')
        gmsh.option.setNumber('Mesh.MeshSizeMax', .71)
        previous = gmsh.model.list()
    try:
        with pytest.raises(RuntimeError, match='failed meshing a volume'):
            kn.tet.refine(model)
        assert bool(gmsh.isInitialized()) == active
        if active:
            assert gmsh.model.list() == previous
            assert gmsh.model.getCurrent() == 'existing'
            assert gmsh.option.getNumber('Mesh.MeshSizeMax') == .71
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def test_refine_in_memory(monkeypatch, tmp_path):
    import subprocess
    import tempfile

    gmsh = pytest.importorskip('gmsh')
    source = _sample(periodic=True)
    path = kn.export(source, tmp_path/'reference.geo', mesh_size=.35)
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(str(path))
        gmsh.model.mesh.generate(3)
        gmsh.write(str(tmp_path/'reference.msh'))
    finally:
        gmsh.finalize()
    reference = kn.tet.read_gmsh(tmp_path/'reference.msh', source=source)

    def forbidden(*args, **kwargs):
        pytest.fail('refine must use only the in-memory Gmsh SDK')

    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setattr(tempfile, 'TemporaryDirectory', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    for name in ('open', 'merge', 'write'):
        monkeypatch.setattr(gmsh, name, forbidden)
    refined = kn.tet.refine(source, mesh_size=.35)
    assert not gmsh.isInitialized()
    assert refined.phases == reference.phases
    np.testing.assert_allclose(refined.grain_table().volumes, reference.grain_table().volumes)
    np.testing.assert_allclose(refined.grain_table().covariances,
                               reference.grain_table().covariances, atol=1e-10)
    np.testing.assert_allclose(refined.contacts().measures, reference.contacts().measures)


def test_refine_preserves_active_session_and_source(tmp_path, monkeypatch):
    gmsh = pytest.importorskip('gmsh')
    model = kn.tet.load(_sample().save(tmp_path/'source.npz'))
    original = model.tets.copy()
    monkeypatch.chdir(tmp_path)
    gmsh.initialize()
    try:
        gmsh.model.add('existing')
        gmsh.model.geo.addPoint(1., 2., 3., tag=17)
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber('Mesh.Binary', 1)
        gmsh.option.setNumber('Mesh.ElementOrder', 2)
        gmsh.option.setNumber('Mesh.MeshSizeFactor', .7)
        fine = kn.tet.refine(model, mesh_size=.25)
        assert gmsh.model.getCurrent() == 'existing'
        assert gmsh.model.getEntities() == [(0, 17)]
        assert gmsh.option.getNumber('Mesh.Binary') == 1
        assert gmsh.option.getNumber('Mesh.ElementOrder') == 2
        assert gmsh.option.getNumber('Mesh.MeshSizeFactor') == .7
    finally:
        gmsh.finalize()
    assert len(fine.tets) > len(original)
    assert fine.phases == model.phases
    np.testing.assert_array_equal(model.tets, original)
    np.testing.assert_allclose(fine.grain_table().volumes, model.grain_table().volumes)
    assert sorted(tmp_path.iterdir()) == [tmp_path/'source.npz']
