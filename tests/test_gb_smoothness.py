import numpy as np
import pytest

from kanapy.tet.gb_smoothness import bending_energy, face_neighbors
from kanapy.tet.voronoi_surface import build_voronoi_surface


def test_planar_faces_and_bending_derivative():
    mesh = build_voronoi_surface([[.2, .2, .5], [.8, .2, .5], [.5, .8, .5]], np.ones(3))
    pairs = face_neighbors(mesh)
    assert len(pairs) > 0
    s = mesh.surface
    assert np.all(s.source_faces[pairs[:, 0]] == s.source_faces[pairs[:, 1]])
    assert np.all(s.boundary_ids[pairs] == 0)
    def energy(x):
        return bending_energy(mesh, x, pairs, .7)
    assert energy(s.points)[0] < 1e-25
    rng = np.random.default_rng(42)
    x = s.points + .02*rng.normal(size=s.points.shape)
    d = rng.normal(size=x.shape)
    e, g = energy(x)
    assert e > 0
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-12)
    fd = (energy(x+1e-6*d)[0]-energy(x-1e-6*d)[0])/2e-6
    assert fd == pytest.approx((g*d).sum(), abs=1e-7)
