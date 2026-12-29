"""Physical target inputs and end-to-end triaxial grain checks."""
import json

import numpy as np
import pytest

import kanapy as kn
from kanapy.analysis import AxialTilt, LogNormal, MicrostructureParameters
from kanapy.analysis.grain_statistics import ebsd_target, estimate_count, quantiles
from kanapy.tet.objective import loss_gradient

LAWS = dict(equivalent_diameter=(.6, 0., 12.), aspect_ratio=(.2, 0., 2.),
            tilt_angle=(1., .3), diameter_bounds=(3., 25.), aspect_bounds=(1., 4.))
AXES = dict(major_axis=[5., 6.], intermediate_axis=[4., 3.], minor_axis=[2., 2.],
            tilt_angle=(1., .3))


def test_native_parameters_are_named_and_independent():
    p = MicrostructureParameters(**LAWS)
    assert p.equivalent_diameter == LogNormal(log_std=.6, location=0., scale=12.)
    assert p.aspect_ratio.scale == 2.
    assert p.tilt_angle.concentration == 1.
    assert AxialTilt.from_mean_angle(mean_angle=.4, concentration=2.).mean_angle == pytest.approx(.4)
    target = kn.analysis.native_target(p)
    assert target == kn.analysis.native_target(*LAWS.values())
    target['gs_param'][0] = 4.
    assert p.to_target()['gs_param'][0] == .6
    with pytest.raises(ValueError, match='object'):
        kn.analysis.native_target(p, aspect_bounds=(1, 2))


@pytest.mark.parametrize('power', [0., .5, 1.])
def test_2d_same_inversion_as_ebsd(power):
    p = MicrostructureParameters(**LAWS, dimension=2, depth_power=power)
    assert p.to_target() == ebsd_target(*LAWS.values(), depth_power=power)
    assert p.equivalent_diameter_3d.scale == p.to_target()['gs_param'][2]


def test_from_report_preserves_fit_metadata_and_units():
    image = kn.analysis.LabelMap2D(np.repeat([1, 2, 3], [1, 5, 20])[:, None],
                                   spacing=(.001, .002), unit='mm')
    report = kn.analysis.measure(image, plan=kn.analysis.Plan2D(image, censor='none'))
    bounds = dict(diameter_bounds=(.1, 30.), aspect_bounds=(1., 30.))
    with pytest.raises(ValueError, match='diameter_bounds, aspect_bounds'):
        MicrostructureParameters.from_report(report)
    p = MicrostructureParameters.from_report(report, **bounds)
    assert p.to_target() == kn.analysis.infer_3d(report, **bounds)
    assert p.dimension == 2
    assert p.equivalent_diameter.scale > 1.


@pytest.mark.parametrize('changes, message', [
    (dict(dimension=4), 'dimension'), (dict(depth_power=-1), 'depth_power'),
    (dict(diameter_bounds=(10, 4)), 'diameter_bounds'),
    (dict(aspect_bounds=(.9, 2)), 'aspect_bounds'),
    (dict(aspect_bounds=(2, 2+1e-14)), 'too narrow'),
    (dict(aspect_ratio=[-.5, 0, 3]), 'aspect_ratio'),
    (dict(equivalent_diameter=(0, 0, 50)), 'equivalent_diameter'),
    (dict(equivalent_diameter=(.2, 1, 5), dimension=2), 'zero location'),
    (dict(tilt_angle=(1, 90)), 'phase'), (dict(tilt_angle=(-1, 0)), 'concentration'),
    (dict(tilt_angle=(1, np.nan)), 'finite'), (dict(aspect_ratio=None), 'Missing'),
])
def test_errors_on_construction(changes, message):
    with pytest.raises(ValueError, match=message):
        MicrostructureParameters(**(LAWS | changes))


def test_narrow_cutoffs_and_inconsistent_axes():
    with pytest.warns(UserWarning, match='narrow'):
        MicrostructureParameters(**(LAWS | dict(diameter_bounds=(10, 11))))
    for change in (dict(intermediate_axis=[6, 3]), dict(major_axis=[0, 6]),
                   dict(minor_axis=[2]), dict(intermediate_axis=None),
                   dict(diameter_bounds=(1, 10)), dict(dimension=2)):
        with pytest.raises(ValueError):
            MicrostructureParameters(**(AXES | change))


def test_empirical_axes_count_quantiles_and_plot():
    import matplotlib.pyplot as plt
    p = MicrostructureParameters(**AXES)
    target = json.loads(json.dumps(p.to_target(), allow_nan=False))
    d, r = quantiles(target, 2)
    np.testing.assert_allclose(d**3, [36., 40.])
    np.testing.assert_allclose(r, [2.5, 3.])
    assert estimate_count(target, 8.) == round(6*512/(np.pi*38))
    model = kn.generate(p, domain=kn.Domain.cube(8., periodic=True), method='tet',
                        options=kn.tet.Options(n_grains=16, max_steps=2, anisotropy=1))
    assert model.result.history[-1]['axis_lengths'] > 0
    assert model.metadata['options']['prolate_weight'] == 0.
    fig, axes = kn.analysis.plot_comparison(model, p)
    np.testing.assert_allclose(axes[1].lines[0].get_xdata(), [2.5, 2.5, 3.])
    plt.close(fig)


def test_paired_axis_laws():
    p = MicrostructureParameters.from_axis_distributions(
        major_axis=(.2, 0, 10), intermediate_axis=(.2, 0, 8), minor_axis=(.2, 0, 5),
        axis_bounds=((5, 15), (4, 12), (2.5, 7.5)), tilt_angle=(.5, 0), samples=32)
    np.testing.assert_allclose(np.array(p.major_axis)/p.intermediate_axis, 1.25)
    np.testing.assert_allclose(quantiles(p.to_target(), 17)[1], 2.)


def test_axis_energy_and_derivatives():
    p = MicrostructureParameters(**AXES).to_target()
    lengths = np.array(p['axis_lengths'])
    volume = np.prod(lengths, axis=1)*np.pi/6
    cov = np.array([np.diag(x*x/20) for x in lengths])
    weights = (.4, 1.2, 0.)
    assert loss_gradient(volume, cov, p, weights)[0] == pytest.approx(0.)
    cov[0, 1, 1] *= .7
    volume = volume*np.array([1.13, .93])
    energy, dv, dc, info = loss_gradient(volume, cov, p, weights)
    assert energy > 0 and info['axis_lengths'] > 0
    rng = np.random.default_rng(42)
    v = rng.normal(size=volume.shape)
    c = rng.normal(size=cov.shape)
    c += c.transpose(0, 2, 1)
    def f(h):
        return loss_gradient(volume+h*v, cov+h*c, p, weights)[0]
    assert (f(1e-6)-f(-1e-6))/2e-6 == pytest.approx(v@dv+np.sum(c*dc), rel=1e-6)


def test_voxel_retains_axis_triplets():
    from kanapy.voxel import _sample_principal_diameters
    target = MicrostructureParameters(**AXES).to_target()
    lengths, tilt = _sample_principal_diameters(target, 512., 23)
    assert set(map(tuple, lengths)) == {(5., 2., 4.), (6., 2., 3.)}
    assert len(tilt) == estimate_count(target, 8.)
