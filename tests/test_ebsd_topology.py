import numpy as np
import pytest

from kanapy.ebsd_topology import grain_neighborhoods
from kanapy.tet.gb_morphing import bcc_mesh
from kanapy.tet.surface_quality import junction_statistics, section_neighborhoods
from kanapy.tet.voronoi_surface import build_voronoi_surface


def test_corner_contact_is_not_a_neighbor():
    t = grain_neighborhoods([[7, 9], [3, 5]], dx=2., dy=3.)
    assert t['neighbors'][7] == [3, 9]
    assert t['contact_length'] == {(3, 7): 3., (5, 9): 3., (7, 9): 2., (3, 5): 2.}
    assert t['junction_counts'] == {3: 0, 4: 1}
    assert t['junctions'] == [dict(row=.5, column=.5, grains=[3, 5, 7, 9], order=4)]
    assert t['higher_order_fraction'] == 1
    assert t['interior']['mean'] is None


@pytest.mark.parametrize('labels, triple, ambiguous, masked', [
    ([[1, 2], [1, 3]], 1, 0, 0),
    ([[1, 2], [3, 1]], 0, 1, 0),
    ([[1, 2], [2, 1]], 0, 1, 0),
    ([[1, 2], [3, 0]], 0, 0, 1),
    ([[0]], 0, 0, 0),
])
def test_local_classification(labels, triple, ambiguous, masked):
    t = grain_neighborhoods(labels)
    assert t['junction_counts'] == {3: triple, 4: 0}
    assert t['ambiguous_corners'] == ambiguous
    assert t['masked_corners'] == masked
    assert t['higher_order_fraction'] == (0 if triple else None)


def test_interior_and_mask():
    a = np.ones((5, 5), int)
    a[2, 2] = 2
    assert grain_neighborhoods(a)['interior']['histogram'] == {1: 1}
    a[2, 1] = 0
    assert grain_neighborhoods(a)['interior']['count'] == 0


def test_sub_lattice_shift_and_sections():
    regular = bcc_mesh(78, 50., seed=None)
    shifted = bcc_mesh(78, 50., seed=None, sublattice_offset=(.09, .09, 0))
    assert junction_statistics(regular)['counts'][4] == 24
    stats = junction_statistics(shifted)
    assert set(stats['counts']) == {3}
    assert stats['higher_order_length_fraction'] == 0
    assert stats['five_plus_vertices'] == 0
    mesh = build_voronoi_surface([[.2,.5,.5],[.8,.5,.5]], [1.,1.,1.])
    cut = section_neighborhoods(mesh, .37)
    assert cut['neighbors'] == {1: {2}, 2: {1}}
    assert cut['interior_degrees'] == []
    with pytest.raises(ValueError):
        section_neighborhoods(mesh, .5)
