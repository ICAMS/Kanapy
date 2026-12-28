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


@pytest.mark.parametrize('periodic', [False, True])
def test_generation_controls_and_tet_quality(periodic):
    from kanapy.tet.gb_morphing import bcc_mesh, morph
    model = _generated(periodic, seed=51, steps=4)
    row = model.result.history[-1]
    assert model.metadata['options']['prolate_weight'] == .3
    assert row['elongation'] >= 0 and row['minor_axis'] >= 0
    assert row['out_of_plane'] >= 0
    x = model.points[model.tets]
    det = np.linalg.det(x[:, 1:]-x[:, :1])
    assert np.all(det > 0)
    edges = sum(((x[:, i]-x[:, j])**2).sum(axis=1) for i in range(4) for j in range(i))
    q = 12*(det/2)**(2/3)/edges
    assert row['min_mean_ratio'] == pytest.approx(q.min())
    assert row['tets_below_01'] == np.sum(q < .1)
    old = tet.Options(n_grains=16, max_steps=4, shape=1., min_det_ratio=.15,
                      prolate_weight=0., tet_quality_weight=0.)
    legacy = tet.generate(TARGET, domain=model.domain, options=old, seed=51)
    expected = morph(bcc_mesh(16, 3., seed=51, periodic=periodic), TARGET,
                     weights=(1., 1., .05), bending=.2, shape=1., min_det_ratio=.15, max_steps=4)
    np.testing.assert_array_equal(legacy.result.trajectory, expected.trajectory)


@pytest.mark.parametrize('invalid', [dict(shape=-1), dict(min_det_ratio=0.),
                                     dict(tet_quality_weight=-.1), dict(prolate_weight=1.1),
                                     dict(minor_axis_weight=-1.), dict(out_of_plane_weight=np.nan)])
def test_invalid_morph_controls(invalid):
    with pytest.raises(ValueError):
        tet.generate(TARGET, domain=Domain.cube(3.), options=tet.Options(n_grains=16, **invalid))


def test_nonzero_depth_preserves_transverse_anisotropy_unless_overridden():
    from kanapy.analysis.grain_statistics import ebsd_target
    target = ebsd_target([.6, 0, 1.5], [.2, 0, 2.], [1., 0.], depth_power=.5)
    for chosen, expected in [(None, 0.), (1., 1.)]:
        options = tet.Options(n_grains=16, max_steps=0, prolate_weight=chosen)
        model = tet.generate(target, domain=Domain.cube(3.), options=options)
        assert model.metadata['options']['prolate_weight'] == expected
        assert ('elongation' in model.result.history[0]) == bool(expected)
