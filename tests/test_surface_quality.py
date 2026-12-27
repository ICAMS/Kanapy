import numpy as np
import pytest
from kanapy.tet.voronoi_surface import build_voronoi_surface
from kanapy.tet.surface_quality import diagnose_surface


def test_analytical_split_and_scaling():
    centers = np.array([[.25,.5,.5],[.75,.5,.5]])
    mesh = build_voronoi_surface(centers, [1,1,1])
    q = diagnose_surface(mesh)
    internal = mesh.boundary.boundary_ids == 0
    np.testing.assert_allclose(q.face_areas[internal], 1.)
    np.testing.assert_allclose(q.triangle_min_angles[mesh.surface.boundary_ids == 0], 45.)
    assert not q.problematic_faces.any()
    scaled = diagnose_surface(build_voronoi_surface(centers*7, [7,7,7]))
    np.testing.assert_allclose(scaled.face_areas, q.face_areas*49)
    np.testing.assert_allclose(scaled.triangle_min_angles, q.triangle_min_angles)
    np.testing.assert_array_equal(scaled.problematic_faces, q.problematic_faces)


def test_junction_thresholds_and_face_flags():
    mesh = build_voronoi_surface([[.2,.2,.5],[.8,.2,.5],[.5,.8,.5]], [1,1,1])
    q = diagnose_surface(mesh, min_junction=2., min_face_area=10., min_angle=60.)
    np.testing.assert_allclose(q.junction_lengths, 1.)
    assert q.short_junctions.all()
    assert q.small_faces.sum() == (mesh.boundary.boundary_ids == 0).sum()
    assert not q.problematic_faces[mesh.boundary.boundary_ids != 0].any()
    with pytest.raises(ValueError):
        diagnose_surface(mesh, min_angle=-1)


def test_continuous_metrics_and_apd_residuals():
    from kanapy.core.power_diagram import AnisotropicPowerDiagram
    centers = np.array([[.25,.5,.5],[.75,.5,.5]])
    mesh = build_voronoi_surface(centers,[1,1,1])
    apd = AnisotropicPowerDiagram(centers,np.tile(np.eye(3),(2,1,1)),[1,1,1])
    q = diagnose_surface(mesh,diagram=apd)
    report = q.summary()
    assert report['junction_length']['min'] is None
    assert report['triangle_min_angle_degrees']['min'] > 0
    assert report['apd_equality']['max'] < 1e-12
    apd.weights[0] = .1
    moved = diagnose_surface(mesh,diagram=apd)
    np.testing.assert_allclose(moved.apd_equality_residuals,.1/q.reference_length**2)
    assert moved.summary()['apd_dominance']['max'] > 0
    scaled = diagnose_surface(build_voronoi_surface(centers*7,[7,7,7]))
    assert scaled.summary()['triangle_min_angle_degrees'] == pytest.approx(report['triangle_min_angle_degrees'])
