"""Analytical fixtures independent of EBSD reconstruction and both generators."""
import numpy as np
import pytest

from kanapy import analysis as a
from kanapy._contracts import Contacts, Domain, GrainTable, LabelMap2D


def test_rectangle_area_and_side_lengths():
    image = LabelMap2D([[7, 7, 9], [7, 7, 9]], spacing=(3, 1))
    report = a.measure(image)
    np.testing.assert_array_equal(report.measures, [12, 6])
    np.testing.assert_allclose(report.centroids, [[3, 1], [3, 2.5]])
    np.testing.assert_allclose(report.covariances[0], np.diag([36., 4.])/12)
    np.testing.assert_allclose(report.diameter, np.sqrt(np.array([48., 24.])/np.pi))
    np.testing.assert_allclose(report.aspect, [3., 6.])
    np.testing.assert_allclose(report.tilt, [0., 0.])
    np.testing.assert_allclose(report.contacts.measures, [6.])
    assert not report.selected.any()
    rotated = a.measure(LabelMap2D(image.labels.T, spacing=image.spacing[::-1]))
    np.testing.assert_allclose(rotated.tilt, np.pi/2)
    assert np.isnan(a.measure(LabelMap2D([[1]])).tilt[0])


def test_profile_identity_and_censoring():
    image = LabelMap2D([[9, 9, 9], [4, 8, 4], [9, 9, 9]])
    report = a.measure(image)
    assert report.degrees[report.selected].tolist() == [4]
    assert report.topology['junction_counts'] == {3: 4, 4: 0}
    assert sorted(report.image.parent_ids.values()) == [4, 4, 8, 9, 9]
    c = a.two_point(report.image, [(2, 0)], kinds=('same_grain', 'same_parent'))
    assert c.probabilities['same_grain'][0] == 0.
    assert c.probabilities['same_parent'][0] == 1.
    masked = LabelMap2D([[9, 0, 9], [4, 8, 4], [9, 9, 9]])
    assert not a.measure(masked).selected.any()


def test_masked_direct_pair_counts_and_direction():
    image = LabelMap2D([[5, 5, 3, 0]], [[0, 0, 2, 0]], spacing=(2., .25))
    shifts = [(0, 0), (0, 1), (0, -1), (0, 3), (2, 0)]
    corr = a.two_point(image, shifts)
    np.testing.assert_array_equal(corr.support, [3, 2, 2, 0, 0])
    np.testing.assert_allclose(corr.displacements[2], [0., -.25, 0.])
    np.testing.assert_allclose(corr.probabilities['same_grain'], [1., .5, .5, np.nan, np.nan])
    np.testing.assert_allclose(corr.probabilities[0, 2][:3], [0., .5, 0.])
    np.testing.assert_allclose(corr.probabilities[2, 0][:3], [0., 0., .5])
    assert corr.probabilities[0, 0][0] == pytest.approx(2/3)
    wrapped = a.two_point(image, [(0, 3)], wrap=True)
    assert wrapped.support[0] == 2
    assert wrapped.probabilities['same_grain'][0] == .5


class Slab:
    domain = Domain((4., 2., 1.), origin=(1., 2., 3.), periodic=True)

    def grain_table(self):
        return GrainTable([5, 9], [0, 2], [4., 4.], [[2., 3., 3.5], [4., 3., 3.5]],
                          np.tile(np.diag([4., 4., 1.])/12, (2, 1, 1)))

    def contacts(self):
        return Contacts([[5, 9], [5, 9]], [2., 2.], [[0, 0, 0], [-1, 0, 0]])

    def sample_labels(self, points):
        assert np.all(points >= self.domain.origin)
        assert np.all(points < self.domain.origin+self.domain.size)
        return np.where(points[:, 0] >= 3, 9, 5)


def test_native_profiles_and_comparison(tmp_path):
    native = a.measure(Slab())
    assert native.dimension == 3 and np.isnan(native.tilt).all()
    np.testing.assert_array_equal(native.degrees, [1, 1])
    assert native.topology['contacts_per_grain'] == {5: 2, 9: 2}
    assert native.topology['area_density'] == .5
    x = np.indices((4, 2))[0]
    image = LabelMap2D(np.where(x >= 2, 19, 17), np.where(x >= 2, 2, 0))
    plan = a.Plan2D.from_map(image, censor='none', two_point=('same_grain', 'phase'))
    report = a.measure(image, plan=plan)
    cuts = a.sections(Slab(), plan=plan, offsets_um=[.25, .75])
    np.testing.assert_allclose(cuts[0].image.origin, [1., 2., 3.25])
    comparison = a.compare(report, cuts, plan=plan)
    assert comparison['log_diameter_w1'] == 0
    assert comparison['degree_total_variation'] == 0
    assert comparison['tilt_support'] == (0, 0)
    assert comparison['by_phase'][2]['diameter_support'] == (1, 2)
    assert all(v == 0 for v in comparison['two_point_rmse'].values())
    with pytest.raises(ValueError, match='dimension'):
        a.compare(native, cuts)
    with pytest.raises(ValueError, match='phase_id'):
        a.infer_3d(report)
    inferred = a.infer_3d(report, phase_id=2)
    assert inferred['provenance']['profile_count'] == 1
    assert inferred['om_param'] == [0., 0.]
    import matplotlib.pyplot as plt
    fig, axes = a.plot_comparison(report, cuts)
    try:
        assert len(axes) == 3
        fig.savefig(tmp_path/'comparison.png')
    finally:
        plt.close(fig)


def test_window_placement_and_finite_masks():
    image = LabelMap2D([[1], [0], [1], [1], [1], [1]])
    plan = a.Plan2D.from_map(image)
    with pytest.raises(ValueError, match='exceeds'):
        a.sections(Slab(), plan=plan, offsets_um=[.25])
    cut, = a.sections(Slab(), plan=plan, offsets_um=[.25], tile=True)
    np.testing.assert_array_equal(cut.image.valid, image.valid)
    assert sorted(cut.image.parent_ids.values()) == [5, 5, 9]
    np.testing.assert_array_equal(cut.measures, [1, 2, 2])
    assert not cut.selected.any()


def test_angular_moment_and_known_log_distance():
    first = LabelMap2D([[1, 1], [1, 1]], spacing=(2., 1.))
    second = LabelMap2D([[8, 8], [9, 9]], spacing=(2., 1.))
    plan = a.Plan2D.from_map(first, censor='none')
    ref = a.measure(first, plan=plan)
    metrics = a.compare(ref, a.measure(second, plan=plan))
    assert metrics['log_diameter_w1'] == pytest.approx(np.log(2)/2)
    assert metrics['log_aspect_w1'] == pytest.approx(np.log(2))
    assert metrics['degree_total_variation'] == 1
    law = a.infer_3d(ref)
    assert abs(law['om_param'][1]) == pytest.approx(np.pi)
    assert law['provenance']['tilt_count'] == 1


def test_plan_rejects_mismatched_mask_and_impossible_phase_assignment():
    plan = a.Plan2D.from_map(LabelMap2D([[1, 1]]))
    with pytest.raises(ValueError, match='mask'):
        a.measure(LabelMap2D([[0, 1]]), plan=plan)
    with pytest.raises(ValueError, match='one phase'):
        a.measure(LabelMap2D([[1, 1]], [[0, 1]]))


@pytest.mark.parametrize('wrapped', [True, False])
def test_fft_matches_direct_masked_phase_cross_correlation(wrapped):
    rng = np.random.default_rng(42)
    image = LabelMap2D(rng.integers(0, 5, (8, 7)), rng.integers(0, 3, (8, 7)))
    lags = rng.integers(-9, 10, (81, 2))
    direct = a.two_point(image, lags, wrap=wrapped)
    fft = a.two_point(image, lags, wrap=wrapped, method='fft')
    np.testing.assert_array_equal(direct.support, fft.support)
    for key in direct.probabilities:
        np.testing.assert_allclose(direct.probabilities[key], fft.probabilities[key])


def test_lost_grain_and_phase_volume_residual():
    errors = a.sampling_errors(Slab(), np.full((2, 1, 3), 9))
    np.testing.assert_allclose(errors['residual'], [-4, 4])
    assert errors['lost_volume'] == 4.
    assert errors['phase_residual'] == {0: -4., 2: 4.}
    assert errors['lost_ids'].tolist() == [5]
    with pytest.raises(ValueError, match='Unknown sampled'):
        a.sampling_errors(Slab(), np.ones((1, 1, 1), int))


def test_minimum_profile_size_affects_focal_sample_only():
    image = LabelMap2D([[1, 1, 1, 2]])
    plan = a.Plan2D.from_map(image, min_pixels=2, censor='none', two_point=('same_grain',))
    measured = a.measure(image, plan=plan)
    np.testing.assert_array_equal(measured.selected, [True, False])
    assert measured.degrees.tolist() == [1, 1]
    assert measured.correlations.support[0] == 4
    assert a.infer_3d(measured)['provenance']['min_pixels'] == 2
    with pytest.raises(ValueError, match='Censoring'):
        a.compare(measured, a.measure(image))


def test_target_comparison_uses_bounded_laws_and_axial_tilt():
    import matplotlib.pyplot as plt
    from scipy.stats import lognorm, vonmises

    target = a.native_target([.7, 0, 15], [.1, 0, 5], [.1, 1.5], (2, 8), (3, 7))
    report = a.measure(Slab())
    fig, axes = a.plot_comparison({'RVE': Slab(), 'Report': report}, target)
    try:
        for ax, law, bounds in zip(axes[:2], [lognorm(.7, scale=15), lognorm(.1, scale=5)],
                                   [(2, 8), (3, 7)]):
            x, p = ax.lines[0].get_data()
            lo, hi = law.cdf(bounds)
            np.testing.assert_allclose((law.cdf(x)-lo)/(hi-lo), p, atol=1e-12)
            np.testing.assert_array_equal(ax.lines[1].get_data(), ax.lines[2].get_data())
        angles, p = axes[2].lines[0].get_data()
        expected = vonmises.cdf(2*np.radians(angles)-np.pi, .1, loc=1.5)
        np.testing.assert_allclose(p, expected-expected[0], atol=1e-12)
        # The two largest eigenvalues coincide for each slab.
        assert len(axes[2].lines) == 1
    finally:
        plt.close(fig)


def test_model_target_comparison_handles_point_masses_and_rejects_planar_data():
    import matplotlib.pyplot as plt

    target = a.native_target([0, 0, 2], [0, 0, 3], [0, 0])
    fig, axes = a.plot_comparison(Slab(), target)
    try:
        np.testing.assert_array_equal(axes[1].lines[0].get_xdata(), 3.)
        np.testing.assert_array_equal(axes[1].lines[1].get_xdata(), 2.)
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match='3D'):
        a.plot_comparison(a.measure(LabelMap2D([[1]])), target)


def test_finite_sections_match_cropped_observation():
    class FiniteSlab(Slab):
        domain = Domain((4., 2., 1.), origin=(1., 2., 3.), periodic=False)

    x = np.indices((6, 6))[0]
    valid = np.ones_like(x, bool)
    valid[1, 1] = False
    image = LabelMap2D(np.where(x >= 3, 19, 17), np.where(x >= 3, 2, 0), valid,
                       spacing=(1., .5), origin=(3., 4., 0.))
    plan = a.Plan2D.from_map(image, min_pixels=2, censor='none',
                             two_point=('same_grain', 'phase'), lags=[(0, 0), (1, 0), (5, 0)])
    slab = FiniteSlab()
    with pytest.raises(ValueError, match='plan.fit'):
        a.sections(slab, plan=plan, offsets_um=[.25])
    fitted = plan.fit(slab.domain)
    assert fitted.window.labels.shape == (4, 4)
    np.testing.assert_array_equal(fitted.window.origin, [4., 4.5, 0.])
    np.testing.assert_array_equal(fitted.window.valid, valid[1:5, 1:5])
    assert plan.window.labels.shape == (6, 6)
    reference = a.measure(fitted.window, plan=fitted)
    cuts = a.sections(slab, plan=fitted, offsets_um=[.25, .75])
    score = a.compare(reference, cuts, plan=fitted)
    assert score['diameter_support'] == (2, 4)
    assert score['log_diameter_w1'] == score['log_aspect_w1'] == 0.
    assert score['paired_lags'] == 2
    assert all(v == 0. for v in score['two_point_rmse'].values())
    with pytest.raises(ValueError, match='periodic'):
        a.sections(slab, plan=fitted, offsets_um=[.5], tile=True)
    with pytest.raises(ValueError, match='exceeds'):
        a.sections(slab, plan=fitted, offsets_um=[1.1])
    with pytest.raises(ValueError, match='whole pixel'):
        plan.fit(Domain.cube(.2))


def test_density_laws_and_planar_target():
    import matplotlib.pyplot as plt
    from scipy.stats import lognorm, vonmises
    from kanapy.analysis.grain_statistics import ebsd_target

    target = ebsd_target([.7, 0., 15.], [.2, 0., 2.], [1., .2], (2, 8), (1, 3))
    for dimension in (2, 3):
        fig, axes = a.plot_comparison(Slab(), target, target_dimension=dimension,
                                      kind='density', bins=5)
        try:
            x, y = axes[0].lines[0].get_data()
            if dimension == 2:
                assert x[-1] > 8.
                np.testing.assert_allclose(y, lognorm.pdf(x, .7, scale=15))
            else:
                assert 2 <= x[0] < x[-1] <= 8
                sigma, loc, scale = target['gs_param']
                law = lognorm(sigma, loc, scale)
                np.testing.assert_allclose(y, law.pdf(x)/(law.cdf(8)-law.cdf(2)))
            angle, pdf = axes[2].lines[0].get_data()
            expected = vonmises.pdf(2*np.radians(angle)-np.pi, 1., loc=.2)*np.pi/90
            np.testing.assert_allclose(pdf, expected)
            hist = axes[0].patches[0].get_data()
            assert np.dot(np.diff(hist.edges), hist.values) == pytest.approx(1.)
        finally:
            plt.close(fig)


def test_empirical_density_and_mixed_dimension_plots():
    import matplotlib.pyplot as plt

    image = LabelMap2D([[1, 1, 2], [1, 1, 2]])
    planar = a.measure(image, plan=a.Plan2D(image, censor='none'))
    fig, axes = a.plot_comparison(planar, [planar, planar], kind='density')
    try:
        for ax in axes:
            first, second = (patch.get_data() for patch in ax.patches)
            np.testing.assert_array_equal(first.edges, second.edges)
            np.testing.assert_allclose(first.values, second.values)
        assert axes[2].get_ylabel() == 'Probability mass'
    finally:
        plt.close(fig)
    fig, axes = a.plot_comparison({'model': Slab()}, planar)
    try:
        assert '2D' in axes[0].lines[0].get_label()
        assert '3D' in axes[0].lines[1].get_label()
        assert 'tilt' in axes[2].get_xlabel()
    finally:
        plt.close(fig)
    native = a.native_target([0, 0, 2], [0, 0, 3], [0, 0])
    with pytest.raises(ValueError, match='2D fit'):
        a.plot_comparison(Slab(), native, target_dimension=2)
    fig, axes = a.plot_comparison(Slab(), native, kind='density')
    assert 'point mass' in axes[0].lines[0].get_label()
    plt.close(fig)
