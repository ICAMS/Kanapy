"""Audit the assembled solid without using the builder's periodic correspondence."""
from copy import deepcopy
from itertools import product
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial import cKDTree

from kanapy.tet.gb_morphing import bcc_mesh, morph, star_tets
from kanapy.tet.gb_paraview import write_vtu
from kanapy.analysis.grain_statistics import native_target
from kanapy.tet.surface_quality import junction_statistics


def _match_faces(points, tets, labels, length):
    """Match all outward tet facets by periodic barycentre, then check winding."""
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    owners = labels.repeat(4)
    xyz = points[faces]
    center = xyz.mean(axis=1)
    # A shift keeps the exact BCC symmetry planes away from the modulo cut.
    wrapped = (center / length + .357) % 1.
    pairs = cKDTree(wrapped, boxsize=1.).query_pairs(1.e-9, output_type='ndarray')
    assert np.array_equal(np.sort(pairs.ravel()), np.arange(len(faces))), 'unmatched facet'
    i, j = pairs.T
    shift = np.rint((center[i] - center[j])/length).astype(int)
    reverse = xyz[j, ::-1] + shift[:, None]*length
    err = np.minimum.reduce([np.max(abs(xyz[i] - np.roll(reverse, k, axis=1)), axis=(1, 2))
                             for k in range(3)])
    assert err.max() < 1.e-9*length
    same = ~shift.any(axis=1)
    # Triangles internal to the selected patch must be welded, not coincident.
    np.testing.assert_array_equal(np.sort(faces[i[same]]), np.sort(faces[j[same]]))
    assert np.all(owners[i[~same]] != owners[j[~same]])
    assert np.all(np.any(shift != 0, axis=0))
    assert np.max(abs(shift)) == 1
    gb = owners[i] != owners[j]
    return np.column_stack((owners[i[gb]], owners[j[gb]], shift[gb])), xyz[i[gb]]


def _sample_coverage(xyz, length):
    """Locate random probes in translated copies by barycentric coordinates."""
    probes = np.random.default_rng(815).uniform(0, length, (512, 3))
    tree = cKDTree(probes)
    lo, hi = xyz.min(axis=1), xyz.max(axis=1)
    mid = (lo + hi)/2
    radius = np.linalg.norm(hi - lo, axis=1)/2
    assert np.all(lo >= -length) and np.all(hi <= 2*length)
    inverse = np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
    hits = np.zeros(len(probes), int)
    for offset in product((-length, 0., length), repeat=3):
        idx = np.flatnonzero(np.all((hi + offset >= 0) & (lo + offset <= length), axis=1))
        if not len(idx):
            continue
        candidates = tree.query_ball_point(mid[idx] + offset, radius[idx])
        tet = np.repeat(idx, [len(row) for row in candidates])
        if not len(tet):
            continue
        probe = np.concatenate(candidates).astype(int)
        delta = probes[probe] - offset - xyz[tet, 0]
        bary = np.einsum('ij,ijk->ik', delta, inverse[tet])
        inside = (bary >= 0).all(axis=1) & (bary.sum(axis=1) <= 1)
        np.add.at(hits, probe[inside], 1)
    np.testing.assert_array_equal(hits, np.ones_like(hits))


def _audit(points, tets, labels, length):
    xyz = points[tets]
    volumes = np.linalg.det(xyz[:, 1:] - xyz[:, :1])/6
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(length**3, rel=1.e-9)
    contacts, triangles = _match_faces(points, tets, labels, length)
    _sample_coverage(xyz, length)
    return contacts, triangles, volumes


@pytest.mark.parametrize('count', [16, 54])
def test_unclipped_bcc_contacts(count):
    length = 3.
    mesh = bcc_mesh(count, length, periodic=True, seed=None)
    points, tets, labels = star_tets(mesh)
    contacts, triangles, volumes = _audit(points, tets, labels, length)
    ids, index = np.unique(labels, return_inverse=True)
    assert len(ids) == count
    np.testing.assert_allclose(np.bincount(index, volumes), length**3/count)
    # Rebuild entire planar polygons by their neighbour and image. A cubic
    # BCC cell has six squares and eight regular hexagons of equal edge size.
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2
    inverse = contacts[:, [1, 0, 2, 3, 4]].copy()
    inverse[:, 2:] *= -1
    directed = np.vstack((contacts, inverse))
    pitch = length / np.cbrt(count/2)
    stats = junction_statistics(mesh)
    assert stats['counts'] == {3: 12*count}
    assert stats['lengths'][3] == pytest.approx(12*count*pitch/np.sqrt(8))
    for grain in ids:
        mask = directed[:, 0] == grain
        neighbors, row = np.unique(directed[mask, 1:], axis=0, return_inverse=True)
        assert len(neighbors) == 14
        assert len(np.unique(neighbors[:, 0])) == (11 if count == 16 else 14)
        areas = np.sort(np.bincount(row, np.tile(area, 2)[mask]))
        np.testing.assert_allclose(areas[:6], pitch**2/8)
        np.testing.assert_allclose(areas[6:], 3*np.sqrt(3)*pitch**2/16)

    # Break the translated skin without changing the correspondence metadata.
    corrupted = points.copy()
    corrupted[np.argmax(points[:, 0]), 0] += .001
    with pytest.raises(AssertionError, match='unmatched facet'):
        _match_faces(corrupted, tets, labels, length)


def test_periodic_solid_after_motion_and_vtu_roundtrip(tmp_path):
    length = 3.
    mesh = bcc_mesh(54, length, seed=101, periodic=True, size_variance=.0004,
                    sublattice_offset=(.02, -.03, .04))
    target = native_target([.25, 0., 1.], [.2, 0., 1.35], [1., .3])
    result = morph(mesh, target, weights=(1., 1., .02), max_steps=4)
    assert len(result.history) > 1
    assert np.all(np.diff([r['energy'] for r in result.history]) < 0)
    path = write_vtu(result.mesh, tmp_path/'whole.vtu', anchors=result.anchors)
    root = ElementTree.parse(path)
    def read(name, dtype):
        return np.fromstring(root.find(f".//DataArray[@Name='{name}']").text,
                             dtype=dtype, sep=' ')
    points = read('Points', float).reshape(-1, 3)
    tets = read('connectivity', int).reshape(-1, 4)
    labels = read('GrainID', int)
    assert np.all(read('types', int) == 10)
    assert len(np.unique(labels)) == 54
    _audit(points, tets, labels, length)
    master = read('MasterNodeID', int)
    shift = read('ImageShift', int).reshape(-1, 3)
    assert np.all((0 <= master) & (master < len(points)))
    np.testing.assert_array_equal(master[master], master)
    np.testing.assert_allclose(points - points[master], length*shift, atol=1.e-9*length)
    assert set(np.count_nonzero(shift, axis=1)) == {0, 1, 2, 3}
    tree = cKDTree((points/length + .357) % 1., boxsize=1.)
    i, j = tree.query_pairs(1.e-9, output_type='ndarray').T
    np.testing.assert_array_equal(master[i], master[j])


def test_periodic_master_gradient_and_rollback():
    """Recover the initial gradient from the first displacement (unit mobility)."""
    length = 3.
    mesh = bcc_mesh(16, length, seed=202, periodic=True)
    target = native_target([.25, 0., 1.5], [.2, 0., 1.35], [1., .3])
    options = dict(weights=(1., 1., .02), quality_target=.96, length_target=.7)
    result = morph(mesh, target, **options, max_steps=1)
    assert len(result.history) == 2
    x = mesh.surface.points
    h = length / np.cbrt(len(mesh.grain_ids))
    dx = result.mesh.surface.points - x
    grad = -dx * result.history[0]['gradient']/(h*h*result.history[1]['step'])
    # Derive equivalence independently from coordinates. Probe displacement of
    # a whole class, including the derivative contributed by every occurrence.
    tree = cKDTree((x/length + .357) % 1., boxsize=1.)
    groups = tree.query_ball_tree(tree, 1.e-9)
    seam = np.flatnonzero([len(row) > 1 for row in groups])
    node = seam[np.argmax(np.linalg.norm(grad[seam], axis=1))]
    copies = groups[node]
    np.testing.assert_allclose(grad[copies], np.repeat(grad[node:node+1], len(copies), axis=0),
                               atol=1.e-11)
    for axis in range(3):
        energies = []
        eps = 1.e-6*h
        for sign in (-1, 1):
            perturbed = deepcopy(mesh)
            perturbed.surface.points[copies, axis] += sign*eps
            perturbed.boundary.points[:] = perturbed.surface.points[:len(perturbed.boundary.points)]
            energies.append(morph(perturbed, target, **options, max_steps=0).history[0]['energy'])
        numerical = (energies[1] - energies[0])/(2*eps)
        assert numerical == pytest.approx(grad[node, axis], abs=2.e-7, rel=2.e-5)

    # Change the origin without clipping the lifted shells. Both energy and
    # the complete first displacement should be invariant under translation.
    moved = deepcopy(mesh)
    offset = length*np.array([.26, -.12, .17])
    moved.surface.points += offset
    moved.boundary.points[:] = moved.surface.points[:len(moved.boundary.points)]
    moved.centers += offset
    translated = morph(moved, target, **options, max_steps=1)
    np.testing.assert_allclose(translated.mesh.surface.points - moved.surface.points,
                               dx, rtol=0., atol=1.e-9*length)
    assert translated.history[0]['energy'] == pytest.approx(result.history[0]['energy'], abs=1.e-10)

    rejected = morph(mesh, target, **options, max_steps=1, initial_step=100., max_backtracks=0)
    assert rejected.rejections[0]['reason'] == 'geometry'
    np.testing.assert_array_equal(rejected.mesh.surface.points, x)


def test_reselecting_whole_grain_images():
    """Moving the origin changes which grains share literal, welded facets."""
    from kanapy.tet.gb_periodic import periodic_voronoi
    from kanapy.tet.grain_moments import grain_moments

    mesh = bcc_mesh(16, 3., periodic=True, seed=None, sublattice_offset=(.02, -.03, .04))
    offset = np.array([.22, -.31, .45])
    shifted = mesh.centers/mesh.box_size + offset
    wrap = np.floor(shifted)
    assert np.unique(wrap, axis=0).shape[0] > 1
    other = periodic_voronoi(shifted - wrap, mesh.box_size, mesh.periodic.dimensions)
    original, moved = grain_moments(mesh), grain_moments(other)
    np.testing.assert_allclose(moved.volumes, original.volumes, atol=1e-10)
    np.testing.assert_allclose(moved.covariances, original.covariances, atol=1e-10)
    np.testing.assert_allclose(moved.centroids - original.centroids,
                               (offset - wrap)*mesh.box_size, atol=1e-10)
    assert junction_statistics(mesh)['counts'] == junction_statistics(other)['counts']
    _audit(*star_tets(other), 3.)
