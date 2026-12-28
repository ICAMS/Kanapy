import json

import numpy as np
import pytest

from kanapy.tet.gb_morphing import bcc_mesh, morph, save_replay, star_tets, _safe
from kanapy.analysis.grain_statistics import native_target
from kanapy.tet.grain_moments import grain_moments


def test_reference_and_solver_replay(tmp_path):
    base = bcc_mesh(16, 10., seed=None)
    mesh = bcc_mesh(16, 10., seed=23)
    x = mesh.surface.points.copy()
    assert len(mesh.grain_ids) == 16
    assert not np.array_equal(base.surface.points, x)
    np.testing.assert_array_equal(base.surface.triangles, mesh.surface.triangles)
    t = native_target([.25, 0, 4.5], [.2, 0, 1.35], [1., .3])
    options = dict(max_steps=10, weights=(1.,1.,.02))
    result = morph(mesh, t, **options)
    again = morph(bcc_mesh(16, 10., seed=23), t, **options)
    np.testing.assert_array_equal(result.trajectory, again.trajectory)
    np.testing.assert_array_equal(x, mesh.surface.points)
    np.testing.assert_array_equal(result.mesh.surface.triangles, mesh.surface.triangles)
    assert len(result.history) > 2
    assert np.all(np.diff([r['energy'] for r in result.history]) < 0)
    fixed = np.isclose(x, 0) | np.isclose(x, 10.)
    for points in result.trajectory:
        np.testing.assert_array_equal(points[fixed], x[fixed])
        m = grain_moments(mesh, points=points)
        assert np.sum(m.volumes) == pytest.approx(1000.)
        assert np.min(m.volumes) > 0
    points, tets, labels = star_tets(result.mesh, result.anchors)
    det = np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]])
    assert np.all(det > 0)
    np.testing.assert_allclose(np.bincount(labels, weights=det/6)[1:], m.volumes)
    filename = tmp_path/'trajectory.npz'
    save_replay(result, filename)
    with np.load(filename) as trace:
        np.testing.assert_array_equal(trace['points'], result.trajectory)
        assert json.loads(str(trace['history']))[-1]['energy'] == result.history[-1]['energy']


def test_rejection_rollback():
    mesh = bcc_mesh(9, 1.)
    t = native_target([.01, 0, 1000.], [.2, 0, 2.], [1., 0.])
    result = morph(mesh, t, max_steps=2, initial_step=10., max_backtracks=0)
    assert result.status == 'geometry_limited'
    assert result.rejections[0]['reason'] == 'geometry'
    np.testing.assert_array_equal(mesh.surface.points, result.mesh.surface.points)


def test_continuous_guard_and_invalid_shell():
    # A half turn collapses an element halfway through despite valid endpoints.
    assert not _safe(np.eye(3), np.diag([-1., -1., 1.]), np.array([[0,1,2]]),
                     np.zeros((1,3)), 1.e-6)
    mesh = bcc_mesh(9, 1.)
    mesh.surface.triangles[0] = mesh.surface.triangles[0, ::-1]
    with pytest.raises(ValueError):
        star_tets(mesh)


def test_near_cubic_reference_breaks_square_contacts_on_all_sides():
    from kanapy.tet.surface_quality import junction_statistics

    # The count-only rule fits a 3 x 4 x 5 corner array exactly.
    old = bcc_mesh(180, 50., seed=None, sublattice_offset=(.1, .1, 0.))
    assert len(old.grain_ids) == 180
    assert junction_statistics(old)['counts'][4] > 0
    opts = dict(count_tolerance=.05, boundary_inset=.05, seed=101)
    m = bcc_mesh(180, 50., **opts)
    assert len(m.grain_ids) == 5**3 + 4**3
    stats = junction_statistics(m)
    assert set(stats['counts']) == {3}
    assert stats['five_plus_vertices'] == 0
    for side in range(1, 7):
        exterior = np.flatnonzero(m.surface.boundary_ids == side)
        owners = {m.surface.face_grains[i][0] for i in exterior}
        # 25 outer-layer sites and all 16 adjacent body sites.
        assert len(owners) == 41


def test_offsets_move_both_sublattices_on_the_requested_axes():
    base = bcc_mesh(9, 5., seed=None)
    shift = np.array([.02, -.03, .04])
    moved = bcc_mesh(9, 5., seed=None, sublattice_offset=shift)
    delta = moved.centers - base.centers
    np.testing.assert_allclose(delta[:8], np.tile(shift*5/1.5, (8, 1)))
    np.testing.assert_allclose(delta[8], -shift*5/1.5)
    for kwargs in (dict(count_tolerance=-.1), dict(boundary_inset=-.01),
                   dict(boundary_inset=.05, sublattice_offset=(0., .25, 0.))):
        with pytest.raises(ValueError):
            bcc_mesh(9, 5., **kwargs)


@pytest.mark.parametrize('inset', [0., .02])
def test_exterior_bcc_sites_keep_shift_and_clip_the_cells(inset):
    shift = np.array([.04, -.04, 0.])
    m = bcc_mesh(9, 5., seed=None, boundary_inset=inset, sublattice_offset=shift)
    np.testing.assert_allclose(m.centers[0], (inset+shift)*5/(1+2*inset))
    assert m.centers.min() < 0 and m.centers.max() > 5
    points, tets, _ = star_tets(m)
    assert points.min() >= -1e-10 and points.max() <= 5+1e-10
    volumes = np.linalg.det(points[tets[:, 1:]]-points[tets[:, :1]])/6
    assert volumes.min() > 0 and volumes.sum() == pytest.approx(125.)


def test_edge_balance_gradient_and_populations():
    from kanapy.tet.gb_shape_energy import edge_groups, edge_shape_energy

    mesh = bcc_mesh(35, 10., boundary_inset=0., sublattice_offset=(.04, .04, 0.))
    m = grain_moments(mesh)
    groups = edge_groups(mesh, m.ids)
    # One non-corner grain per box edge in a 2 x 2 x 2 corner array.
    # Grains touching both walls but missing the edge must be excluded.
    assert len(groups[0]) > 0 and [len(g) for g in groups[1]] == [4, 4, 4]
    c = m.covariances
    direction = np.random.default_rng(42).standard_normal(c.shape)
    direction += direction.transpose(0, 2, 1)
    energy, grad = edge_shape_energy(c, groups, .4)
    assert energy > 0
    step = 1.e-6
    plus, minus = [edge_shape_energy(c+s*step*direction, groups, .4)[0] for s in (1, -1)]
    assert (plus-minus)/(2*step) == pytest.approx(np.sum(grad*direction), abs=1.e-7)
    target = native_target([.2, 0, 3.5], [.2, 0, 1.8], [1., .3])
    result = morph(mesh, target, weights=(0, 0, 0), shape=0., junction=0., bending=0.,
                   edge_balance=.4, max_steps=5)
    assert result.history[-1]['edge_balance'] < energy


def test_tetrahedral_quality_gradient_and_scale_invariance():
    from kanapy.tet.gb_morphing import _tet_penalty

    x = np.array([[1., 0., 0.], [0., 1., 0.], [.2, .4, .01], [0., 0., 1.]])
    triangles = np.array([[0, 1, 2], [0, 1, 3]])
    def f(points):
        return _tet_penalty(points, triangles, np.zeros((2, 3)), 4.)

    value, grad, quality = f(x)
    assert quality[0] < .2 < quality[1] and value > 0
    np.testing.assert_allclose(f(3*x)[2], quality)
    h = np.random.default_rng(5).normal(size=x.shape)
    eps = 1.e-7
    diff = (f(x+eps*h)[0]-f(x-eps*h)[0])/(2*eps)
    assert diff == pytest.approx((grad*h).sum(), rel=1.e-7)
