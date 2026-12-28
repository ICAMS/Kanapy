"""Geometry and reproducibility of optional BCC initialization controls."""
import numpy as np
import pytest

import kanapy as kn
from kanapy.tet.gb_morphing import bcc_mesh
from kanapy.tet.grain_moments import grain_moments
from kanapy.tet.surface_quality import junction_statistics


@pytest.mark.parametrize('angle', [0., np.pi/4, np.pi/2, 3*np.pi/4])
def test_principal_direction_on_cubic_lattice(angle):
    target = kn.analysis.native_target([.15, 0, 1.4], [.2, 0, 2.], [5., 2*angle-np.pi])
    mesh = bcc_mesh(54, 30, periodic=True, target=target, anisotropy=1, jitter=0)
    cov = grain_moments(mesh).covariances
    _, axes = np.linalg.eigh(cov)
    alignment = axes[:, :, 2] @ [np.cos(angle), np.sin(angle), 0.]
    np.testing.assert_allclose(abs(alignment), 1., atol=1e-8)


def test_one_transverse_period_and_seeded_noise():
    def sites(seed, wave, noise):
        return bcc_mesh(54, 30, seed=seed, jitter=0, periodic=True,
                        center_wave=wave, center_jitter=noise).centers

    reference = sites(0, 0, 0)
    expected = reference + .5*np.sin(2*np.pi*reference[:, [1, 2, 0]]/30)
    np.testing.assert_allclose(sites(0, .05, 0), expected)
    moved = sites(23, .05, .01)
    assert np.abs(moved-expected).max() <= .1
    np.testing.assert_array_equal(moved, sites(23, .05, .01))
    assert not np.array_equal(moved, sites(24, .05, .01))


@pytest.mark.parametrize('periodic', [False, True])
def test_initialization_and_morph(periodic):
    target = kn.analysis.native_target([.7, 0, 15.], [.1, 0, 5], [.1, 1.5],
                                       diameter_bounds=(2., 8.), aspect_bounds=(3, 7))
    shift = .05 if periodic else .1
    options = kn.tet.Options(max_steps=2, sublattice_offset=(shift, shift, 0),
                             anisotropy=1., center_wave=.05, center_jitter=.01)
    model = kn.generate(target, domain=kn.Domain.cube(20., periodic=periodic),
                        method='tet', seed=23, options=options)
    result = model.result
    assert len(result.history) == 3
    assert result.history[0]['min_mean_ratio'] > .1
    assert result.history[-1]['min_mean_ratio'] > 0
    assert not junction_statistics(result.mesh)['counts'].get(4, 0)
    np.testing.assert_allclose(grain_moments(result.mesh).volumes.sum(), 20.**3)


@pytest.mark.parametrize('kwargs', [
    dict(anisotropy=1), dict(anisotropy=-.1), dict(anisotropy=1.1),
    dict(center_wave=np.nan), dict(center_jitter=-.1),
    dict(center_wave=.2, center_jitter=.05), dict(seed=None, center_jitter=.01),
])
def test_invalid_initialization(kwargs):
    with pytest.raises(ValueError):
        bcc_mesh(54, 30, **kwargs)


def test_warning_on_poor_periodic_combination():
    target = kn.analysis.native_target([.7, 0, 15.], [.1, 0, 5], [.1, 1.5],
                                       diameter_bounds=(2., 8.), aspect_bounds=(3, 7))
    with pytest.warns(RuntimeWarning, match='initial tetrahedra'):
        bcc_mesh(64, 20., seed=23, periodic=True, target=target, anisotropy=1.,
                 sublattice_offset=(.1, .1, 0), center_wave=.05, center_jitter=.01)
