"""Native FE adapter, whole-grain translation, sampling and portable archive."""
from itertools import product

import numpy as np
import pytest

from kanapy import tet
from kanapy._contracts import Domain, OrientationAssignment
from kanapy.analysis.grain_statistics import native_target


TARGET = native_target([.15, 0., 1.4], [.2, 0., 1.5], [1., .3])


def _generated(periodic=True, seed=None, steps=0):
    domain = Domain.cube(3., origin=(-1., 5., 8.), periodic=periodic)
    options = tet.Options(n_grains=16, max_steps=steps)
    return tet.generate(TARGET, domain=domain, options=options, seed=seed)


def test_periodic_nearest_seed_and_image_contacts():
    model = _generated()
    d = model.domain
    points = np.random.default_rng(42).uniform(-4., 7., (500, 3))
    # Independently construct both BCC arrays in fractional coordinates.
    cell = np.array(list(product((0., 1.), repeat=3)))
    seeds = np.vstack([cell+.25, cell+.75])/2
    distance = points[:, None]/3 - seeds[None]
    expected = 1+np.argmin(np.sum((distance-np.rint(distance))**2, axis=2), axis=1)
    np.testing.assert_array_equal(model.sample_labels(points+d.origin), expected)
    # The translated physical node class crosses all three repeat planes.
    node = np.flatnonzero(np.count_nonzero(model.shifts, axis=1) == 3)[0]
    assert model.sample_labels(model.points[node]) == model.sample_labels(model.points[model.master[node]])
    contacts = model.contacts()
    assert len(contacts.pairs) == 16*14//2
    assert len(np.unique(contacts.pairs, axis=0)) == 16*11//2
    assert np.any(contacts.shifts)
    table = model.grain_table()
    np.testing.assert_allclose(table.centroids, d.origin+3*seeds)
    np.testing.assert_allclose(table.volumes, 27./16)
    assert model.sample_labels(np.empty((0, 3))).shape == (0,)


@pytest.mark.parametrize('periodic', [True, False])
def test_export_after_reload_without_solver(periodic, tmp_path):
    model = _generated(periodic=periodic, seed=51, steps=2)
    table = model.grain_table()
    euler = np.random.default_rng(3).uniform(0, 1, (len(table.ids), 3))
    model.orientations = OrientationAssignment(table.ids[::-1], table.phase_ids[::-1],
                                               euler[::-1], unit='deg')
    other = tet.load(model.save(tmp_path/'sample.npz'))
    assert other.result is None
    assert other.metadata['seed'] == 51 and other.time == 0.
    assert other.orientations.unit == 'deg'
    np.testing.assert_allclose(other.orientations.aligned(table), euler)
    for name in ('master', 'shifts', 'points', 'tets', 'grain_ids'):
        np.testing.assert_array_equal(getattr(other, name), getattr(model, name))
    np.testing.assert_allclose(other.grain_table().covariances, table.covariances)
    coarse = other.sampling_report(other.sample_grid((1, 1, 1)))
    assert len(coarse['lost_ids']) == len(table.ids)-1
    assert coarse['lost_volume'] > 0
    fine = other.sample_grid((8, 9, 10))
    assert fine.shape == (8, 9, 10)
    np.testing.assert_array_equal(fine, model.sample_grid(fine.shape))
    report = other.sampling_report(fine)
    assert report['lost_volume'] == 0
    assert report['sampled_volumes'].sum() == pytest.approx(27.)
    assert report['phase_fraction_errors'][0] == pytest.approx(0.)
    xyz, labels = other.surface_faces(table.ids[:1])
    assert np.all(labels == table.ids[0]) and len(xyz)
    if not periodic:
        with pytest.raises(ValueError, match='outside'):
            other.sample_labels([10., 3., 1.])


def test_invalid_mesh_and_inputs():
    model = _generated()
    args = (model.points, model.tets, model.grain_ids, model.domain, model.phases)
    with pytest.raises(ValueError, match='master'):
        tet.TetRVE(*args)
    with pytest.raises(ValueError, match='correspondence'):
        tet.TetRVE(*args, master=model.master, shifts=-model.shifts)
    with pytest.raises(ValueError, match='grid'):
        model.sample_grid([1., 2., 3.])
    with pytest.raises(ValueError, match='cubic'):
        tet.generate(TARGET, domain=Domain([2., 3., 4.]))
    with pytest.raises(ValueError, match='Nonfinite'):
        model.sample_labels([np.nan, 0., 0.])
