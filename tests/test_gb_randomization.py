from xml.etree import ElementTree

import numpy as np
import pytest

from kanapy.tet.gb_morphing import bcc_mesh, randomize_sizes, star_tets
from kanapy.tet.grain_moments import grain_moments
from kanapy.tet.gb_paraview import write_vtu


def test_randomized_size_and_connectivity():
    base = bcc_mesh(35, 10., seed=101)
    moved = bcc_mesh(35, 10., seed=101, size_variance=.04**2)
    same = randomize_sizes(base, .04**2, seed=101)
    other = randomize_sizes(base, .04**2, seed=202)
    np.testing.assert_array_equal(moved.surface.points, same.surface.points)
    assert not np.allclose(moved.surface.points, other.surface.points)
    np.testing.assert_array_equal(moved.surface.triangles, base.surface.triangles)
    np.testing.assert_array_equal(base.surface.points, bcc_mesh(35, 10., seed=101).surface.points)
    v = grain_moments(moved).volumes
    assert np.var(np.log(v/grain_moments(base).volumes)/3) == pytest.approx(.04**2)
    assert v.sum() == pytest.approx(1000.)
    star_tets(moved)
    for invalid in (-1., np.nan, np.inf, 1.):
        with pytest.raises(ValueError):
            randomize_sizes(base, invalid, 101)


@pytest.mark.parametrize('surface', [True, False])
def test_vtu_connectivity_and_labels(tmp_path, surface):
    mesh = bcc_mesh(9, 5.)
    path = write_vtu(mesh, tmp_path/'sample.vtu', surface=surface)
    piece = ElementTree.parse(path).find('UnstructuredGrid/Piece')
    def array(name):
        return np.fromstring(piece.find(f".//DataArray[@Name='{name}']").text, sep=' ')
    if surface:
        points = mesh.surface.points
        cells = mesh.surface.triangles
        labels = [a for a, _ in mesh.surface.face_grains]
        np.testing.assert_array_equal(array('BoundaryID'), mesh.surface.boundary_ids)
        np.testing.assert_array_equal(array('NeighborID'), [a if b is None else b for a,b in mesh.surface.face_grains])
    else:
        points, cells, labels = star_tets(mesh)
        assert np.all(array('TetQuality') > 0)
    np.testing.assert_allclose(array('Points'), points.ravel())
    np.testing.assert_array_equal(array('GrainID'), labels)
    np.testing.assert_array_equal(array('connectivity'), cells.ravel())
    np.testing.assert_array_equal(array('offsets'), np.arange(1,len(cells)+1)*cells.shape[1])
    assert np.all(array('types') == (5 if surface else 10))
