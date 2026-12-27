"""Public periodic API and data exchange checks."""
from xml.etree import ElementTree

import numpy as np
import pytest

from kanapy.tet.gb_morphing import bcc_mesh, morph, randomize_sizes, save_replay
from kanapy.tet.gb_paraview import write_vtu
from kanapy.tet.grain_moments import grain_moments
from kanapy.analysis.grain_statistics import native_target
from kanapy.tet.surface_quality import periodic_neighborhoods, section_neighborhoods


def test_periodic_variance_and_replay(tmp_path):
    base = bcc_mesh(16, 5., periodic=True)
    stats = periodic_neighborhoods(base)
    assert stats['connected']
    assert np.all(stats['degrees'] == 11)
    assert np.all(stats['contacts'] == 14)
    mesh = randomize_sizes(base, .0016, seed=101)
    ratio = grain_moments(mesh).volumes/grain_moments(base).volumes
    assert np.var(np.log(ratio)/3) == pytest.approx(.0016)
    target = native_target([.25, 0, 2.], [.2, 0, 1.35], [1., .3])
    result = morph(mesh, target, max_steps=3)
    save_replay(result, tmp_path/'trace.npz')
    with np.load(tmp_path/'trace.npz') as data:
        for x in data['points']:
            np.testing.assert_allclose(x-x[data['master']], data['shifts']*5., atol=1e-12)
        np.testing.assert_array_equal(data['opposite'], mesh.periodic.opposite)
    with pytest.raises(ValueError, match='Edge balance'):
        morph(mesh, target, edge_balance=1.)
    with pytest.raises(ValueError, match='Periodic sections'):
        section_neighborhoods(mesh, 1.)
    with pytest.raises(ValueError, match='16 grains'):
        bcc_mesh(9, 5., periodic=True)
    with pytest.raises(ValueError, match='inset'):
        bcc_mesh(16, 5., periodic=True, boundary_inset=.1)


def test_periodic_skin_is_paired(tmp_path):
    mesh = bcc_mesh(16, 8., periodic=True)
    path = write_vtu(mesh, tmp_path/'skin.vtu', surface=True)
    root = ElementTree.parse(path)

    def read(name):
        return np.fromstring(root.find(f".//DataArray[@Name='{name}']").text, sep=' ', dtype=int)

    assert not read('BoundaryID').any()
    skin = read('DisplaySkin').astype(bool)
    ids = read('InterfaceID')
    owner, neighbor = read('GrainID'), read('NeighborID')
    assert skin.any() and not skin.all()
    for i in np.unique(ids[skin]):
        mask = ids == i
        assert np.all(skin[mask])
        np.testing.assert_array_equal(np.sort(owner[mask]), np.sort(neighbor[mask]))
    assert len(ids)-skin.sum()/2 == len(mesh.surface.triangles)
