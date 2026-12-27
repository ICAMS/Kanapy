import numpy as np
import pytest

from kanapy.tet.voronoi_surface import build_voronoi_surface
from kanapy.tet.grain_moments import grain_moments
from kanapy.tet.gb_shape_energy import shape_gradient, mesh_penalties
from kanapy.tet.gb_morphing import bcc_mesh


def test_two_boxes_and_affine_transform():
    mesh = build_voronoi_surface([[1, 1, 1], [3, 1, 1]], [4, 3, 1], [52, 4])
    m = grain_moments(mesh)
    np.testing.assert_array_equal(m.ids, [4, 52])
    np.testing.assert_allclose(m.volumes, [6., 6.])
    np.testing.assert_allclose(m.centroids, [[3, 1.5, .5], [1, 1.5, .5]])
    np.testing.assert_allclose(m.covariances, [np.diag([4, 9, 1])/12]*2, atol=1e-14)
    transform = np.array([[0, -2, .2], [1, 0, .1], [0, 0, 1.]])
    points = mesh.surface.points @ transform.T + 1
    moved = grain_moments(mesh, points=points)
    np.testing.assert_allclose(moved.volumes, 2*m.volumes)
    np.testing.assert_allclose(moved.centroids, m.centroids @ transform.T + 1)
    np.testing.assert_allclose(moved.covariances, transform @ m.covariances @ transform.T,
                               atol=2e-14)


def test_interface_pressure():
    mesh = build_voronoi_surface([[1, 1, 1], [3, 1, 1]], [4, 3, 1])
    m = grain_moments(mesh)
    direction = np.zeros_like(mesh.surface.points)
    direction[np.isclose(mesh.surface.points[:, 0], 2), 0] = 1.
    for p, expected in (([1, 0], 3.), ([0, 1], -3.), ([1, 1], 0.)):
        g = shape_gradient(mesh, m, p, np.zeros_like(m.covariances))
        assert np.sum(g*direction) == pytest.approx(expected)


def test_shape_and_quality_derivatives():
    mesh = bcc_mesh(16, 5.)
    x = mesh.surface.points
    rng = np.random.default_rng(42)
    direction = rng.normal(size=x.shape)
    p = rng.normal(size=16)
    B = rng.normal(size=(16, 3, 3))

    def value_grad(z):
        m = grain_moments(mesh, points=z)
        parts, grad = mesh_penalties(mesh, z, .6, .9, .92, .8)
        return (sum(parts.values()) + p@m.volumes + (B*m.covariances).sum(),
                grad + shape_gradient(mesh, m, p, B, points=z))

    dx = 1e-6*direction
    fd = (value_grad(x+dx)[0] - value_grad(x-dx)[0])/2e-6
    assert (value_grad(x)[1]*direction).sum() == pytest.approx(fd, rel=1e-7)
