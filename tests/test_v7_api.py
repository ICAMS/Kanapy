"""Public plotting, native dispatch and interchange smoke tests."""
import json
from xml.etree import ElementTree

import numpy as np
import pytest

import kanapy as kn


def _model(method):
    if method == 'voxel':
        labels = 1+np.indices((2, 3, 4))[0]
        return kn.voxel.VoxelRVE(labels, kn.Domain((2, 3, 4), origin=(-1, 0, 0)), {1: 0, 2: 1})
    from kanapy.analysis.grain_statistics import native_target
    target = native_target([.1, 0., 1.], [.1, 0., 1.2], [1., .3])
    return kn.generate(target, domain=kn.Domain.cube(3., periodic=True),
                       method='tet', options=kn.tet.Options(n_grains=16, max_steps=1))


@pytest.mark.parametrize('method', ['voxel', 'tet'])
def test_public_display_and_export(method, tmp_path):
    import matplotlib.pyplot as plt
    model = _model(method)
    table = model.grain_table()
    angles = np.zeros((len(table.ids), 3))
    angles[:, 0] = table.ids/10
    assignment = kn.OrientationAssignment(table.ids[::-1], table.phase_ids[::-1], angles[::-1])
    fig, ax = kn.plot(model, color_by='phase', cutaway=True)
    fig.canvas.draw()
    assert ax.get_zlabel() == 'z (um)'
    plt.close(fig)
    path = kn.export(model, tmp_path/'rve.vtu', orientations=assignment)
    tree = ElementTree.parse(path)

    def array(name):
        return np.fromstring(tree.find(f".//DataArray[@Name='{name}']").text, sep=' ')

    labels = array('GrainID')
    np.testing.assert_allclose(array('BungeEuler_rad').reshape(-1, 3)[:, 0], labels/10)
    xyz = array('Points').reshape(-1, 3)
    cells = array('connectivity').astype(int).reshape(len(labels), -1)
    if method == 'voxel':
        np.testing.assert_array_equal(model.sample_labels(xyz[cells].mean(axis=1)), labels)
        kwargs = {}
    else:
        np.testing.assert_array_equal(array('MasterNodeID'), model.master)
        np.testing.assert_array_equal(cells, model.tets)
        kwargs = {'shape': (6, 7, 8)}
    path = kn.export(model, tmp_path/'rve.json', time=0, orientations=assignment, **kwargs)
    state, = json.loads(path.read_text())
    assert state['time'] == state['time_point'] == 0
    assert {g['grain_id'] for g in state['grains']} == set(table.ids)


def test_wrong_method_and_format(tmp_path):
    with pytest.raises(ValueError, match='method'):
        kn.generate({}, domain=kn.Domain.cube(1), method='auto')
    with pytest.raises(ValueError, match='Supported'):
        kn.export(_model('voxel'), tmp_path/'rve.xxx')
