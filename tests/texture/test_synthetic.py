"""Synthetic orientation laws, weighting, diagnostics and legacy angle units."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from orix.quaternion import symmetry

import kanapy as kn
from kanapy._crystal import get_backend


def table(volumes, phases=None, reverse=False):
    n = len(volumes)
    idx = np.arange(n)[::-1] if reverse else np.arange(n)
    return kn.GrainTable(idx + 10, np.zeros(n, int) if phases is None else np.array(phases)[idx],
                         np.array(volumes)[idx], np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)))


def test_random_haar_and_order_independence():
    grains = table(np.ones(2500))
    assigned, target = kn.texture.random(grains=grains, seed=13, return_target=True)
    again = kn.texture.random(grains=table(grains.volumes, reverse=True), seed=13)
    np.testing.assert_allclose(again.aligned(grains), assigned.euler)
    assert assigned.unit == 'rad'
    q = get_backend().from_euler(assigned.euler)
    np.testing.assert_allclose(q.T @ q / len(q), .25*np.eye(4), atol=.015)
    np.testing.assert_allclose(target[0].evaluate(q), 1.)


def test_unimodal_angle_units_and_width():
    grains = table(np.ones(2000))
    kwargs = dict(grains=grains, symmetry='1', seed=5)
    a, target = kn.texture.unimodal(center=[0, 0, 0], halfwidth=7.5, return_target=True, **kwargs)
    b = kn.texture.unimodal(center=[0, 0, 0], halfwidth=np.deg2rad(7.5), unit='rad', **kwargs)
    np.testing.assert_allclose(a.euler, b.euler, atol=1e-12)
    query = get_backend().from_euler([[0, 0, 0], [0, 0, 7.5]], 'deg')
    peak, half = target[0].evaluate(query)
    assert half/peak == pytest.approx(.5)
    k = np.log(.5)/(2*np.log(np.cos(np.deg2rad(7.5)/2)))
    q = get_backend().from_euler(a.euler)
    assert np.mean(1-q[:, 0]**2) == pytest.approx(1.5/(k+2), rel=.005)


@pytest.mark.parametrize('weighting,count', [('grain', 3), ('volume', 1)])
def test_mixture_indivisible_grains(weighting, count):
    grains = table([6, 1, 1, 1, 1])
    assigned = kn.texture.multimodal(
        grains=grains, centers=[[0, 0, 0], [90, 0, 0]], symmetry='1',
        halfwidths=[.1, .1], fractions=[.6, .4], weighting=weighting)
    first = abs(get_backend().from_euler(assigned.euler)[:, 0]) > .95
    assert first.sum() == count
    weights = grains.volumes if weighting == 'volume' else None
    assert np.average(first, weights=weights) == pytest.approx(.6)


@pytest.mark.parametrize('invalid', [dict(fractions=[.3]), dict(fractions=[np.nan]),
                         dict(halfwidths=[0]), dict(halfwidths=[180]), dict(centers=[[1, 2]]),
                         dict(unit='x'), dict(weighting='x')])
def test_validate_mixture(invalid):
    params = dict(centers=[[0, 45, 0]], halfwidths=[5], fractions=[1])
    params.update(invalid)
    with pytest.raises(ValueError):
        kn.texture.multimodal(grains=table([1]), **params)


def test_multiphase_plot():
    grains = table([1, 2, 1], [0, 0, 8])
    assigned, target = kn.texture.random(grains=grains, symmetry={0: 'm-3m', 8: '6/mmm'},
                                         return_target=True)
    model = SimpleNamespace(orientations=assigned, grain_table=lambda: grains)
    with pytest.raises(ValueError, match='phase'):
        kn.texture.plot_comparison(model, target)
    fig, axes = kn.texture.plot_comparison(model, target, phase=8, poles=[0, 0, 1])
    assert axes.shape == (2, 1)
    top, bottom = [ax.images[0] for ax in axes.flat]
    np.testing.assert_allclose(top.get_array().compressed(), 1)
    assert top.get_clim() == bottom.get_clim()
    plt.close(fig)


def test_identical_fitted_reference():
    grains = table([1, 1])
    assigned = kn.texture.random(grains=grains)
    model = SimpleNamespace(orientations=assigned, grain_table=lambda: grains)
    field = kn.OrientationField(get_backend().from_euler(assigned.euler), [0, 0], {0: 'm-3m'})
    target = kn.texture.fit(field, halfwidth_deg=5)
    fig, axes = kn.texture.plot_comparison(model, target)
    for top, bottom in axes.T:
        np.testing.assert_allclose(top.images[0].get_array(), bottom.images[0].get_array())
    assert '0.0%' in fig._suptitle.get_text()
    plt.close(fig)


@pytest.mark.parametrize('degree', [True, False])
def test_legacy_reconstruction_expects_degrees(monkeypatch, degree):
    def reconstruct(num, **kwargs):
        assert kwargs['kernel_halfwidth'] == pytest.approx(7.5)
        return np.zeros((num, 3)), None, 0, 0

    monkeypatch.setattr(kn.texture, 'texture_reconstruction', reconstruct)
    angles = [0, 45, 0] if degree else [0, np.pi/4, 0]
    kn.texture.createOriset(1, angles, 7.5 if degree else np.deg2rad(7.5),
                            degree=degree, Nbase=100, cs=symmetry.Oh)


def test_pole_projection_direction_and_normalization():
    from kanapy.texture.comparison import _pole_density

    # A passive 90 degree rotation about Z maps specimen Y to crystal X.
    _, target = kn.texture.unimodal(grains=table([1]), symmetry='1', center=[90, 0, 0],
                                    halfwidth=12., return_target=True)
    # Equal-area quadrature in the cosine of the angle to specimen Y.
    y = (np.arange(4096) + .5)/4096
    grid = np.column_stack((np.sqrt(1-y*y), y, np.zeros_like(y)))
    density = _pole_density(target[0], np.array([1., 0., 0.]), grid)
    assert np.argmax(density) == len(y)-1
    assert density.mean() == pytest.approx(1., abs=1.e-5)
    np.testing.assert_allclose(density, _pole_density(target[0], np.array([-1., 0., 0.]), grid))
