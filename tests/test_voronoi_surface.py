"""Geometry and topology checks for the center-only surface mesher."""
from collections import Counter

import numpy as np
import pytest
from kanapy.tet.voronoi_surface import build_voronoi_surface


def volume(mesh, gid):
    s = mesh.surface
    result = 0.
    for tri, pair in zip(s.triangles, s.face_grains):
        sign = 1 if pair[0] == gid else -1 if pair[1] == gid else 0
        a,b,c = s.points[tri]
        result += sign*np.dot(a, np.cross(b,c))/6
    return result


def test_box_and_planar_split():
    one = build_voronoi_surface([[0,0,0]], [2,3,4])
    assert volume(one, 1) == pytest.approx(24)
    assert not len(one.boundary.junction_edges)
    mesh = build_voronoi_surface([[.25,.5,.5],[.75,.5,.5]], [1,1,1], [9,3])
    s = mesh.surface
    internal = s.boundary_ids == 0
    np.testing.assert_allclose(s.points[s.triangles[internal],0], .5)
    assert volume(mesh, 9) == pytest.approx(.5)
    assert volume(mesh, 3) == pytest.approx(.5)
    assert all(pair == (3,9) for pair, keep in zip(s.face_grains, internal) if keep)


def test_five_grain_cluster():
    centers = np.array([[.25,.25,.25],[.25,.75,.75],[.75,.25,.75],
                        [.75,.75,.25],[.5,.5,.5]])
    mesh = build_voronoi_surface(centers, [1,1,1])
    b, s = mesh.boundary, mesh.surface
    assert len(mesh.higher_order_vertices) == 4
    assert len(b.grain_shells) == 5
    assert np.all(s.areas > 0)
    assert sum(volume(mesh, g) for g in mesh.grain_ids) == pytest.approx(1)
    assert all(volume(mesh, g) > 0 for g in mesh.grain_ids)
    # Check equality and dominance over entire planar triangles, not just nodes.
    for tri, (a, c) in zip(s.triangles, s.face_grains):
        if c is None:
            continue
        samples = np.vstack((s.points[tri], s.points[tri].mean(axis=0)))
        costs = np.sum((samples[:,None,:]-centers[None,:,:])**2, axis=2)
        np.testing.assert_allclose(costs[:,a-1], costs[:,c-1], atol=1e-12)
        np.testing.assert_allclose(costs[:,a-1], costs.min(axis=1), atol=1e-12)
    traced = Counter(tuple(sorted((a,c))) for curve in b.junction_curves
                     for a,c in zip(curve.vertices[:-1], curve.vertices[1:]))
    assert traced == Counter(map(tuple, b.junction_edges))
    assert all(len(signature) >= 3 for signature in b.junction_edge_grains)
    # Every triangulated shell edge has two opposite directed incidences.
    for gid in mesh.grain_ids:
        edges = Counter()
        for tri, pair in zip(s.triangles, s.face_grains):
            loop = tri if pair[0] == gid else tri[::-1] if pair[1] == gid else []
            for a,c in zip(loop, np.roll(loop,-1)):
                edges[(a,c)] += 1
        assert edges == Counter({(c,a): count for (a,c), count in edges.items()})


def test_higher_order_line_and_vertex():
    square = build_voronoi_surface([[.2,.2,.5],[.8,.2,.5],[.8,.8,.5],[.2,.8,.5]], [1,1,1])
    assert any(len(g) == 4 for g in square.boundary.junction_edge_grains)
    corners = np.array([[x,y,z] for x in (.2,.8) for y in (.2,.8) for z in (.2,.8)])
    mesh = build_voronoi_surface(corners, [1,1,1])
    assert any(len(g) == 8 for g in mesh.boundary.vertex_grains.values())


@pytest.mark.parametrize('centers,box', [([], [1,1,1]), ([[.5,.5,.5]]*2,[1,1,1]),
                                         ([[2,0,0]],[1,1,1]), ([[0,0,0]],[0,1,1])])
def test_invalid_input(centers, box):
    with pytest.raises(ValueError):
        build_voronoi_surface(centers, box)
