"""Independent analytic and adverse controls for the GB morphing audit."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kanapy.tet.grain_moments import grain_moments
from kanapy.tet.voronoi_surface import build_voronoi_surface


spec = importlib.util.spec_from_file_location(
    "verify", Path(__file__).parents[1]/"examples/RVE_generation/verify_gb_morphing.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def test_reference_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    verify.main(['--report', 'audit.json'])
    states = json.loads(Path('audit.json').read_text())['states']
    assert len(states) == 11
    for state in states:
        assert state['grains'] == 16
        assert state['tetrahedra'] == 496
        assert state['box_volume_error'] < 1e-12
    for state in (states[0], states[-1]):
        assert state['independent_fit']['max_discrepancy'] < 1e-8


def two_boxes():
    return build_voronoi_surface([[.25, 1, 1.5], [.75, 1, 1.5]], [1, 2, 3], [42, 7])


def audit_args(mesh):
    s = mesh.surface
    pairs = np.array([(a, -1 if b is None else b) for a,b in s.face_grains])
    return [s.points.copy(), s.triangles.copy(), pairs, s.boundary_ids, mesh.box_size,
            mesh.grain_ids, mesh.centers.copy()]


def test_two_boxes_moving_face_and_tetra_quadrature():
    mesh = two_boxes()
    mesh.surface.points[np.isclose(mesh.surface.points[:, 0], .5), 0] = .45
    report, tet = verify.audit(*audit_args(mesh))
    g = grain_moments(mesh)
    assert report['tetrahedra'] == 48
    np.testing.assert_array_equal(g.ids, [7, 42])
    np.testing.assert_allclose(g.volumes, [3.3, 2.7])
    np.testing.assert_allclose(g.centroids[:, 0], [.725, .225])
    for key in ('volumes', 'centroids', 'covariances'):
        np.testing.assert_allclose(getattr(g, key), tet[key][::-1], atol=1e-13)


def test_rotated_scaled_reindexed_boxes():
    mesh = two_boxes()
    s = mesh.surface
    r = Rotation.from_rotvec([.2, -.8, .4]).as_matrix()
    s.points[:] = (s.points[::-1] @ r.T)*2 + .75
    s.triangles[:] = len(s.points)-1-s.triangles
    g = grain_moments(mesh)
    np.testing.assert_allclose(g.volumes, 24)
    np.testing.assert_allclose(g.centroids, (mesh.centers[::-1] @ r.T)*2 + .75)
    for c in g.covariances:
        np.testing.assert_allclose(c, r @ np.diag([1, 16, 36]) @ r.T/12, atol=1e-13)


@pytest.mark.parametrize('bad', ['outside', 'label', 'duplicate', 'winding', 'anchor', 'zero'])
def test_invalid_replay(bad):
    args = audit_args(two_boxes())
    x, tri, pairs, boundary, _, _, anchors = args
    if bad == 'outside':
        x[0, 0] = -1
    elif bad == 'label':
        pairs[0, 0] = 123
    elif bad == 'duplicate':
        tri[0] = tri[1]
    elif bad == 'winding':
        i = np.where(boundary == 0)[0][0]
        tri[i] = tri[i, ::-1]
    elif bad == 'anchor':
        anchors[0] = anchors[1]
    else:
        tri[0, 0] = tri[0, 1]
    with pytest.raises(ValueError):
        verify.audit(*args)


@pytest.mark.parametrize('z', [0., 1.])
def test_contact_rejected(z):
    x = np.array([[0,0,0], [1,0,0], [0,1,0], [.2,.2,-z], [.2,.4,z], [.4,.2,z]])
    with pytest.raises(ValueError, match='nonincident'):
        verify.check_nonincident(x, np.arange(6).reshape(2, 3), 1e-10)


def test_statistical_and_penalty_sweep():
    from kanapy.tet.gb_morphing import bcc_mesh
    from kanapy.tet.gb_shape_energy import shape_gradient, mesh_penalties
    from kanapy.tet.gb_smoothness import face_neighbors, bending_energy
    from kanapy.analysis.grain_statistics import native_target
    from kanapy.tet.objective import loss_gradient

    mesh = bcc_mesh(16, 10., seed=43, jitter=.035)
    x = mesh.surface.points
    faces = face_neighbors(mesh)
    target = native_target([.24, 0, 4.6], [.19, 0, 1.65], [.7, .3])
    direction = np.random.default_rng(16).normal(size=x.shape)
    direction[np.isclose(x, 0.) | np.isclose(x, 10.)] = 0

    def terms(y):
        m = grain_moments(mesh, points=y)
        for w in np.eye(3):
            val, dv, dc, info = loss_gradient(m.volumes, m.covariances, target, w)
            yield val, shape_gradient(mesh, m, dv, dc, points=y)
        for w in np.eye(2):
            val, grad = mesh_penalties(mesh, y, *w, quality_target=.8, length_target=.7)
            yield sum(val.values()), grad
        yield bending_energy(mesh, y, faces, 1.)

    exact = np.array([(grad*direction).sum() for val,grad in terms(x)])
    assert np.all(abs(exact) > 1.e-8)
    exact = np.r_[exact, exact.sum()]
    errors = []
    for step in (1e-5, 1e-6, 1e-7):
        a,b = (np.array([v for v,g in terms(x + sign*step*direction)]) for sign in (+1,-1))
        fd = (a-b)/(2*step)
        errors.append(abs(np.r_[fd, fd.sum()]-exact))
    print("Analytic directional derivatives", exact, "absolute errors", np.array(errors))
    assert np.all(np.min(errors, axis=0) < np.maximum(1e-7, 1e-5*abs(exact)))


def test_replay_checks_prolate_terms(tmp_path):
    from kanapy.analysis.grain_statistics import native_target
    from kanapy.tet.gb_morphing import bcc_mesh, morph, save_replay

    target = native_target([.25, 0, 4.5], [.2, 0, 1.35], [1., .3])
    result = morph(bcc_mesh(16, 10., seed=23), target, max_steps=2,
                   prolate_weight=.3, tet_quality_weight=4.)
    path = tmp_path/'replay.npz'
    save_replay(result, path)
    (tmp_path/'target.json').write_text(json.dumps(target))
    verify.main([str(path), '--target', str(tmp_path/'target.json'),
                 '--report', str(tmp_path/'report.json')])
    states = json.loads((tmp_path/'report.json').read_text())['states']
    fit = states[-1]['independent_fit']
    assert {'elongation', 'minor_axis', 'out_of_plane'} <= fit['losses'].keys()
    assert fit['max_discrepancy'] < 1.e-8
