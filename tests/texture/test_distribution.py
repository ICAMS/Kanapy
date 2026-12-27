"""Public orientation services, analytical rotations and volume-aware assignment."""
import numpy as np
import pytest

import kanapy as kn
from kanapy._crystal import get_backend


def _table(order=(0, 1, 2), volumes=(1., 3., 2.)):
    i = list(order)
    return kn.GrainTable(np.array([73, 4, 27])[i], np.array([0, 0, 8])[i],
                         np.array(volumes)[i], np.zeros((3, 3)), np.tile(np.eye(3), (3, 1, 1)))


def _field():
    q = get_backend().from_euler([[0, 0, 0], [30, 0, 0], [30, 0, 0], [30, 0, 0],
                                  [0, 60, 10], [0, 0, 0]], unit='deg')
    return kn.OrientationField(q, [0, 0, 0, 0, 8, -1], {0: 'm-3m', 8: '6/mmm'},
                               valid=np.array([True]*5+[False]))


def test_angle_units_symmetry_equivalence_and_frame():
    service = get_backend()
    q = service.from_euler([[0, 0, 0], [450, 0, 0], [60, 0, 0]], 'deg')
    np.testing.assert_allclose(q[1], [2**-.5, 0, 0, -2**-.5], atol=1e-12)
    restored = service.from_euler(service.to_euler(q))
    np.testing.assert_allclose(abs((q*restored).sum(axis=1)), 1)
    np.testing.assert_allclose(service.misorientation(q[0], q, 'm-3m'),
                               np.deg2rad([0., 0., 30.]), atol=1e-7)
    np.testing.assert_allclose(service.misorientation(q[0], -q, '6/mmm'),
                               np.deg2rad([0., 30., 0.]), atol=1e-7)
    with pytest.raises(ValueError):
        get_backend('unknown')
    with pytest.raises(ValueError):
        service.from_euler([0, 0, 0], unit='unknown')


def test_kernel_normalization_with_uniform_rotation_angle_measure():
    # The identity-centred triclinic kernel only depends on the rotation angle.
    q = np.array([[1., 0., 0., 0.]])
    fitted = kn.texture.fit(kn.OrientationField(q, [0], {0: '1'}))[0]
    theta = np.linspace(0., np.pi, 513)
    query = np.zeros((len(theta), 4))
    query[:, 0], query[:, 1] = np.cos(theta/2), np.sin(theta/2)
    density = fitted.evaluate(query)
    integral = (density*(1-np.cos(theta))).sum()/(len(theta)-1)
    assert integral == pytest.approx(1., abs=1e-10)
    cubic = kn.texture.fit(_field())[0]
    np.testing.assert_allclose(cubic.evaluate(cubic.operators), cubic.evaluate(q)[0])


def test_reduction_and_assignment_are_phase_and_mass_aware():
    field = _field()
    odf = kn.texture.fit(field)
    by_grain = kn.texture.fit(field, weighting='grain', grain_ids=[1, 2, 2, 2, 3, 0])
    np.testing.assert_allclose(by_grain[0].weights, [.5, 1/6, 1/6, 1/6])
    np.testing.assert_allclose(odf[0].weights, .25)
    table = _table()
    reduced = kn.texture.reduce(odf, grains=table, seed=101)
    assignment = kn.texture.assign(reduced, grains=table, seed=101)
    shuffled = _table((1, 2, 0))
    again = kn.texture.reduce(odf, grains=shuffled, seed=101)
    np.testing.assert_allclose(again.assignment.aligned(table), assignment.euler)
    np.testing.assert_allclose(kn.texture.assign(reduced, grains=shuffled).aligned(table),
                               assignment.euler)
    np.testing.assert_allclose(np.rad2deg(assignment.euler[:, 0]), [0, 30, 0], atol=1e-10)
    assert max(reduced.probe_error.values()) < 1e-10
    rgb = kn.texture.ipf_colors(assignment, symmetries=field.symmetries)
    assert rgb.shape == (3, 3) and np.all((0 <= rgb) & (rgb <= 1))
    with pytest.raises(ValueError, match='volumes'):
        kn.texture.assign(reduced, grains=_table(volumes=(3., 1., 2.)))
    with pytest.raises(ValueError, match='phase 8'):
        kn.texture.reduce({0: odf[0]}, grains=table)
    with pytest.raises(ValueError, match='phase 8'):
        kn.texture.ipf_colors(assignment, symmetries={0: 'm-3m'})
    assert set(odf) == {0, 8}


def test_markley_mean_matches_legacy_and_phase_specific_ipf():
    from orix.quaternion import symmetry
    service = get_backend()
    q = service.from_euler([[0, 0, 0], [92, 0, 0], [178, 0, 0]], unit='deg')
    q[2] *= -1
    legacy = kn.texture.mean_orientation_data(q, symmetry.Oh)
    average = service.mean(q, 'm-3m')
    assert abs(average @ legacy) == pytest.approx(1.)
    assert abs(average[0]) == pytest.approx(1.)
    example = kn.OrientationAssignment([5], [2], [[0, 0, 0]], unit='deg')
    rgb = kn.texture.ipf_colors(example, symmetries={2: 'm-3m'})
    np.testing.assert_allclose(rgb, [[1., 0., 0.]], atol=1e-10)
