"""Distribution matching and stereology checks independent of mesh geometry."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import lognorm

from kanapy.tet.objective import loss_gradient
from kanapy.analysis.grain_statistics import (
    ebsd_target, estimate_count, inverse_cdf, native_target, quantiles,
)


def target():
    return native_target([.31, 0, 9.], [.2, 0, 1.8], [2., .7], (6, 14), (.95, 4))


def test_quantiles_count_and_support():
    t = json.loads(json.dumps(target()))
    assert t['aspect_bounds'] == [1, 4]
    d, r = quantiles(t, 19)
    cdf = lognorm(.31, scale=9).cdf
    np.testing.assert_allclose((cdf(d)-cdf(6))/(cdf(14)-cdf(6)), (np.arange(19)+.5)/19)
    assert r.min() >= 1 and r.max() < 4
    shifted = native_target([.3, 2, 7], [.1, 1, .2], [0, 0], (7, 17))
    midpoints, _ = quantiles(shifted, 50000)
    assert estimate_count(shifted, 50) == round(50**3/(np.pi/6*np.mean(midpoints**3)))
    with pytest.raises(ValueError):
        inverse_cdf(t, [0, 1])
    with pytest.raises(ValueError):
        native_target([.3, 0, 8], [0, 0, .8], [0, 0])


@pytest.mark.parametrize('depth', [0., .5, 1.])
def test_inverse_caliper_sampling(depth):
    # Simulate random plane hits by importance sampling an independent 3D law.
    rng = np.random.default_rng(42)
    n = 300000
    d = rng.lognormal(np.log(12), .29, n)
    r = rng.lognormal(np.log(2.2), .17, n)
    minor = d/r**((1+depth)/3)
    caliper = minor*r**depth
    idx = rng.choice(n, size=n, p=caliper/caliper.sum())
    chord = np.sqrt(1-rng.uniform(-1, 1, n)**2)
    dsec = minor[idx]*np.sqrt(r[idx])*chord
    def law(x):
        return [np.log(x).std(), 0, np.exp(np.log(x).mean())]
    t = ebsd_target(law(dsec), law(r[idx]), [1, 0], depth_power=depth)
    np.testing.assert_allclose(t['gs_param'], [.29, 0, 12], rtol=.025)
    np.testing.assert_allclose(t['ar_param'], [.17, 0, 2.2], rtol=.025)
    assert json.loads(json.dumps(t))['provenance']['depth_power'] == depth


def test_depth_sensitivity_and_incompatible_variance():
    args = ([.3, 0, 9], [.2, 0, 1.8], [1, 0])
    t = ebsd_target(*args)
    assert t['provenance']['variance_clipped'] and t['gs_param'][0] == 0
    assert estimate_count(t, 50) > estimate_count(ebsd_target(*args, depth_power=1), 50)
    with pytest.raises(ValueError):
        ebsd_target([.5, 1, 9], *args[1:])


@pytest.mark.parametrize('weights', np.eye(3).tolist()+[[.7, .3, .1]])
def test_directional_derivatives_and_permutation(weights):
    rng = np.random.default_rng(15)
    v = np.array([970., 371., 604., 288.])
    rot = Rotation.random(4, random_state=rng).as_matrix()
    c = rot @ np.array([np.diag(s) for s in ([1, 3, 6], [1, 2, 4],
                                              [2, 3, 5], [2, 6, 9])]) @ rot.transpose(0, 2, 1)
    dv = rng.normal(size=4)*120
    dc = rng.normal(size=c.shape)
    dc += dc.transpose(0, 2, 1)
    loss, p, b, diag = loss_gradient(v, c, target(), weights)
    eps = 1.e-6
    plus, minus = [loss_gradient(v+k*dv, c+k*dc, target(), weights)[0] for k in (eps, -eps)]
    np.testing.assert_allclose((plus-minus)/(2*eps), p@dv+(b*dc).sum(), atol=1e-8)
    other, p2, b2, diag2 = loss_gradient(v[::-1], c[::-1], target(), weights)
    assert other == pytest.approx(loss)
    np.testing.assert_allclose(p, p2[::-1])
    np.testing.assert_allclose(b, b2[::-1])
    assert diag['size_order'] != diag2['size_order']


@pytest.mark.parametrize('gap,angle', [(.0005, .2), (.3, np.pi/2-.006)])
def test_smooth_axis_weight_gradient(gap, angle):
    rot = Rotation.from_euler('y', angle).as_matrix()
    c = rot@np.diag([1, 1-gap, .4])@rot.T
    h = np.array([[.4, .2, .3], [.2, 0, .2], [.3, .2, .1]])
    def f(t):
        return loss_gradient([100], [c+t*h], target(), [0, 0, 1])
    _, _, b, diag = f(0)
    assert 0 < diag['effective_axes'] < 1
    eps = 1.e-8
    np.testing.assert_allclose((f(eps)[0]-f(-eps)[0])/(2*eps), (b*h).sum(), rtol=2.e-6)


def test_ties_and_undefined_axes():
    t = target()
    c = [np.eye(3), np.eye(3), np.diag([1, 1, 3])]
    energy, p, b, diag = loss_gradient([1]*3, c, t)
    assert np.isfinite(energy) and np.isfinite(b).all()
    assert diag['valid_axes'] == 0 and diag['tilt'] >= 2
    np.testing.assert_allclose(p, p[0])
    np.testing.assert_allclose(b[:2], 0, atol=1e-14)
    with pytest.raises(ValueError):
        loss_gradient([1], [np.diag([0, 1, 2])], t)


def test_axial_periodicity_and_exact_midpoint_match():
    t = target()
    d, r = quantiles(t, 3)
    v = np.pi/6*d**3
    c = np.array([np.diag([a*a, 1, 1]) for a in r])
    loss, _, _, diag = loss_gradient(v, c, t)
    assert diag['aspect']+diag['size'] < 1.e-26
    t['om_param'][1] += 2*np.pi
    assert loss_gradient(v, c, t)[0] == pytest.approx(loss)


@pytest.mark.parametrize('blend', [0.3, 1.])
def test_prolate_gradient_and_weighted_losses(blend):
    v = np.array([4., 7., 13.])
    rot = Rotation.random(3, random_state=54).as_matrix()
    c = rot @ np.array([np.diag(s) for s in ([1., 3., 6.], [1., 2., 8.], [2., 4., 5.])]) @ rot.transpose(0, 2, 1)
    h = np.random.default_rng(42).normal(size=c.shape)
    h += h.transpose(0, 2, 1)

    def evaluate(x):
        return loss_gradient(v, x, target(), [0., .7, .1], prolate_weight=blend,
                             minor_axis_weight=.4, out_of_plane_weight=.3)

    energy, _, grad, info = evaluate(c)
    prolate = info['elongation'] + .4*info['minor_axis'] + .3*info['out_of_plane']
    assert energy == pytest.approx(.7*((1-blend)*info['aspect']+blend*prolate)+.1*info['tilt'])
    eps = 1.e-6
    diff = (evaluate(c+eps*h)[0]-evaluate(c-eps*h)[0])/(2*eps)
    assert diff == pytest.approx((grad*h).sum(), abs=1.e-8)


def test_prolate_distinguishes_flat_and_upright_grains():
    t = native_target([0, 0, 1], [0, 0, 3], [0, 0])
    def evaluate(diagonal):
        return loss_gradient([1.], [np.diag(diagonal)], t, [0, 1, 0], prolate_weight=1.)

    aligned, _, _, good = evaluate([9, 1, 1])
    flat, _, _, bad = evaluate([9, 9, 1])
    upright, _, _, vertical = evaluate([1, 1, 9])
    assert good['aspect'] == bad['aspect'] == vertical['aspect'] == 0.
    assert aligned == 0. and flat > upright > 0.
    assert bad['minor_axis'] > 0 and vertical['out_of_plane'] == .5
    np.testing.assert_allclose(evaluate([1, 1, 1])[2], 0., atol=1e-14)
