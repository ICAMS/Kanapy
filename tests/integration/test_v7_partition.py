"""Conformance fixture defined independently of Kanapy's geometry operations."""
from hashlib import sha256
from importlib.resources import files
from itertools import permutations, product
import json

from jsonschema import Draft202012Validator

import numpy as np
import pytest


ORIGIN = np.array([-8., 2., 11.])
SIZE = np.array([6., 4., 9.])
PHASES = {73: 0, 11: 4}
EULER = {73: [.7, .2, .4], 11: [.3, .9, .8]}
SHAPE = (6, 2, 3)


def _tet_arrays(oblique=False):
    # Freudenthal triangulation. Each simplex corresponds to a permutation
    # ordering the fractional coordinates within the brick.
    x = [0, 6] if oblique else [0, 2, 6]
    grid = np.stack(np.meshgrid(x, [0, 4], [0, 9], indexing='ij'), axis=-1)
    points = grid.reshape(-1, 3) + ORIGIN
    tets, labels = [], []
    for slab in range(len(x)-1):
        for order in permutations(range(3)):
            steps = np.eye(3, dtype=int)[list(order)]
            path = np.vstack((np.zeros(3, int), steps.cumsum(axis=0)))
            path[:, 0] += slab
            tet = np.ravel_multi_index(path.T, grid.shape[:-1])
            if np.linalg.det(steps) < 0:
                tet[[1, 2]] = tet[[2, 1]]
            tets.append(tet)
            left = order.index(0) > order.index(1) if oblique else slab == 0
            labels.append(73 if left else 11)
    return points, np.array(tets), np.array(labels)


def _make(kind):
    import kanapy as kn
    domain = kn.Domain(SIZE, origin=ORIGIN)
    # Reverse the order of the native element labels to catch positional joins.
    orientations = kn.OrientationAssignment([11, 73], [4, 0], [EULER[11], EULER[73]])
    if kind == 'voxel':
        labels = np.full(SHAPE, 11)
        labels[:2] = 73
        return kn.voxel.VoxelRVE(labels, domain, PHASES, orientations)
    return kn.tet.TetRVE(*_tet_arrays(kind == 'oblique'), domain, PHASES, orientations)


def _centers(shape):
    return ORIGIN + (np.indices(shape).reshape(3, -1).T+.5)*SIZE/shape


@pytest.mark.parametrize('kind', ['voxel', 'tet'])
def test_rectangular_partition(kind):
    rve = _make(kind)
    table = rve.grain_table()
    order = np.argsort(table.ids)
    np.testing.assert_array_equal(table.ids[order], [11, 73])
    np.testing.assert_array_equal(table.phase_ids[order], [4, 0])
    np.testing.assert_allclose(table.volumes[order], [144., 72.], rtol=1e-11)
    np.testing.assert_allclose(table.centroids[order], [[-4., 4., 15.5], [-7., 4., 15.5]],
                               rtol=1e-11)
    cov = np.array([np.diag([w*w, 16., 81.])/12 for w in (4., 2.)])
    np.testing.assert_allclose(table.covariances[order], cov, rtol=1e-11, atol=1e-11)
    contacts = rve.contacts()
    np.testing.assert_array_equal(np.sort(contacts.pairs, axis=1), [[11, 73]])
    np.testing.assert_allclose(contacts.measures, [36.], rtol=1e-11)
    # Oblique probe plane stays within both cuboids and avoids x = -6.
    i, j = np.indices((19, 17)).reshape(2, -1)
    probes = ORIGIN + np.column_stack((.06 + .3*i, .4 + .1*i + .07*j, .2 + .4*j))
    np.testing.assert_array_equal(rve.sample_labels(probes), np.where(i < 7, 73, 11))


def test_oblique_sampling_and_refinement():
    rve = _make('oblique')
    np.testing.assert_allclose(rve.grain_table().volumes, [108., 108.], rtol=1e-11)
    np.testing.assert_allclose(rve.contacts().measures, [9*np.hypot(6., 4.)], rtol=1e-11)
    for n in (3, 12):
        points = _centers((n, n, 2))
        u, v, _ = ((points-ORIGIN)/SIZE).T
        away = np.abs(u-v) > 1e-10
        labels = rve.sample_labels(points)
        np.testing.assert_array_equal(labels[away], np.where(u[away] < v[away], 73, 11))
        # Ties go to the smaller ID. The volume fraction error halves on doubling n.
        assert abs(np.mean(labels == 73)-.5) == pytest.approx(.5/n)


def _check_state(state, shape):
    raw = files('kanapy.interchange').joinpath('Microstructure_Module.json').read_bytes()
    # MiMeDat-Microstructure-Module commit 16944ae0548d13b33b7649b1f94511f249fed951
    assert sha256(raw).hexdigest() == 'd4a5f193f657c3c2c0c6cd0477fb35b9cca68ca36a7f87d4f1b2e97e809ba0e6'
    data = json.loads(json.dumps([state], allow_nan=False))
    Draft202012Validator(json.loads(raw)).validate(data)
    assert state['time'] == state['time_point'] == 0
    assert state['grid']['status'] == 'undeformed'
    np.testing.assert_allclose(state['grid']['grid_size'], SIZE)
    spacing = SIZE/shape
    np.testing.assert_allclose(state['grid']['grid_spacing'], spacing)
    assert sorted(g['grain_id'] for g in state['grains']) == [11, 73]
    for g in state['grains']:
        gid = g['grain_id']
        assert g['phase_id'] == PHASES[gid]
        np.testing.assert_allclose(g['orientation'], EULER[gid])
        if 'grain_volume' in g:
            assert g['grain_volume'] == pytest.approx({11: 144., 73: 72.}[gid])
    voxels = state['voxels']
    assert len(voxels) == len({v['voxel_id'] for v in voxels}) == np.prod(shape)
    assert {tuple(v['voxel_index']) for v in voxels} == set(product(
        *(range(1, n+1) for n in shape)))
    for voxel in voxels:
        center = ORIGIN+(np.array(voxel['voxel_index'])-.5)*spacing
        np.testing.assert_allclose(voxel['centroid_coordinates'], center)
        gid = 73 if center[0] < -6 else 11
        assert voxel['grain_id'] == gid
        assert voxel['phase_id'] == PHASES[gid]
        np.testing.assert_allclose(voxel['orientation'], EULER[gid])
        if 'voxel_volume' in voxel:
            assert voxel['voxel_volume'] == pytest.approx(np.prod(spacing))


def test_shared_snapshot_after_tet_reload(tmp_path):
    import kanapy as kn
    from kanapy.interchange.mimedat import snapshots
    path = tmp_path/'rve.npz'
    _make('tet').save(path)
    restored = kn.tet.load(path)
    for rve, shape in ((_make('voxel'), SHAPE), (restored, SHAPE), (restored, (9, 5, 2))):
        state, = snapshots(rve, time=0., shape=shape)
        _check_state(state, shape)


def test_matched_palette_and_physical_axes():
    import kanapy as kn
    import matplotlib.pyplot as plt

    palette = {0: (1., 0., 0., 1.), 4: (0., 0., 1., 1.)}
    for kind in ('voxel', 'tet'):
        fig, ax = kn.plot(_make(kind), color_by='phase', colors=palette, camera=(28, -35))
        try:
            assert (ax.elev, ax.azim) == (28, -35)
            for i, name in enumerate('xyz'):
                assert getattr(ax, f'get_{name}label')() == f'{name} (um)'
                np.testing.assert_allclose(getattr(ax, f'get_{name}lim')(),
                                           [ORIGIN[i], ORIGIN[i]+SIZE[i]])
            fig.canvas.draw()
            actual = set(map(tuple, ax.collections[0].get_facecolors()))
            assert actual == set(palette.values())
        finally:
            plt.close(fig)


def test_invalid_snapshot_and_lost_grain(tmp_path):
    import kanapy as kn
    from kanapy.interchange.mimedat import validate

    path = tmp_path/'sample.json'
    rve = _make('tet')
    with pytest.raises(ValueError, match='73'):
        kn.export(rve, path, time=0., shape=(1, 2, 3))
    assert not path.exists()
    kn.export(rve, path, time=0., shape=SHAPE)
    _check_state(json.loads(path.read_text())[0], SHAPE)
    for field, invalid in [('grain_id', 404), ('voxel_index', [1, 1, 1]),
                           ('centroid_coordinates', [0., 0., 0.]), ('phase_id', 4)]:
        states = json.loads(path.read_text())
        states[0]['voxels'][1][field] = invalid
        with pytest.raises(ValueError):
            validate(states)
    states = json.loads(path.read_text())
    del states[0]['grains'][0]['orientation']
    with pytest.raises(ValueError):
        validate(states)
