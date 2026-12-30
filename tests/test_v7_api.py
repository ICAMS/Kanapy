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


def test_generated_models_share_data_attributes(tmp_path):
    target = kn.analysis.native_target([.15, 0, 4], [.2, 0, 1.3], [1., .1], (2, 5), (1, 2))
    box = kn.Domain.cube(8, periodic=True)
    voxel = kn.generate(target, domain=box, method='voxel', seed=22,
                        options=kn.voxel.Options((10, 10, 10), relaxation_steps=0))
    tet = kn.generate(target, domain=box, method='tet', seed=22,
                      options=kn.tet.Options(n_grains=16, max_steps=1))
    tet.save(tmp_path/'tet.npz')
    restored = kn.tet.load(tmp_path/'tet.npz')
    direct = _model('voxel')
    for model in (voxel, tet, restored, direct):
        assert {k for k in vars(model) if not k.startswith('_')} == set(kn.RVE.__annotations__)
        assert isinstance(kn.analysis.measure(model).topology['winding_ids'], np.ndarray)
    for model in (voxel, tet):
        assert model.metadata['seed'] == 22
        assert model.time == 0.
    assert tet.result is not None and restored.result is None
    assert voxel.microstructure is not None and direct.microstructure is None
    for model in (voxel, direct):
        assert model.result is model.points is model.tets is model.master is model.shifts is None
    for model in (tet, restored):
        assert model.microstructure is model.labels is model.spacing is model.winding_ids is None

    tree = ElementTree.parse(kn.export(voxel, tmp_path/'periodic.vtu'))
    assert tree.find(".//DataArray[@Name='MasterNodeID']") is None
    assert tree.find(".//Piece").get('NumberOfCells') == str(voxel.labels.size)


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
    for data in tree.findall('.//Cells/DataArray'):
        assert data.get('NumberOfComponents') == '1'
    for name in ('Points', 'BungeEuler_rad'):
        assert tree.find(f".//DataArray[@Name='{name}']").get('NumberOfComponents') == '3'
    width = 8 if method == 'voxel' else 4
    np.testing.assert_array_equal(array('offsets'), width * np.arange(1, len(labels)+1))
    np.testing.assert_allclose(array('BungeEuler_rad').reshape(-1, 3)[:, 0], labels/10)
    xyz = array('Points').reshape(-1, 3)
    cells = array('connectivity').astype(int).reshape(len(labels), -1)
    if method == 'voxel':
        np.testing.assert_array_equal(model.sample_labels(xyz[cells].mean(axis=1)), labels)
        kwargs = {}
    else:
        assert tree.find(".//DataArray[@Name='ImageShift']").get('NumberOfComponents') == '3'
        np.testing.assert_array_equal(array('MasterNodeID'), model.master)
        np.testing.assert_array_equal(cells, model.tets)
        with pytest.raises(ValueError, match='Set shape'):
            kn.export(model, tmp_path/'missing.json', time=0, orientations=assignment)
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
