"""Hand-calculated cuboid fixtures for xyz grids."""
import numpy as np
import pytest

from kanapy._contracts import Domain
from kanapy.voxel import VoxelRVE, generate, Options


def test_cuboid_moments_contacts_and_cutaway():
    grid = np.broadcast_to(np.array([2, 2, 9])[:, None, None], (3, 2, 1))
    model = VoxelRVE(grid, Domain([6, 8, 3], origin=[-2, 1, 0]), {2: 1, 9: 0})
    m = model.grain_table()
    np.testing.assert_array_equal(m.phase_ids, [1, 0])
    np.testing.assert_allclose(m.volumes, [96, 48])
    np.testing.assert_allclose(m.centroids, [[0, 5, 1.5], [3, 5, 1.5]])
    np.testing.assert_allclose(m.covariances[0], np.diag([16, 64, 9])/12)
    np.testing.assert_array_equal(model.sample_labels(m.centroids), [2, 9])
    np.testing.assert_array_equal(model.contacts().pairs, [[2, 9]])
    np.testing.assert_allclose(model.contacts().measures, [24])
    assert len(model.surface_faces([9])[0]) == 10
    with pytest.raises(ValueError):
        model.sample_labels([10, 4, 2])


def test_lift_periodic_seam_and_winding():
    labels = np.ones((5, 3, 3), dtype=int)
    labels[[0, -1], 1, 1] = 3
    model = VoxelRVE(labels, Domain(labels.shape, periodic=True), {1: 0, 3: 0})
    np.testing.assert_array_equal(model.winding_ids, [1])
    table = model.grain_table()
    np.testing.assert_allclose(table.covariances[1], np.diag([4, 1, 1])/12)
    assert model.sample_labels([-0.5, 1.5, 1.5]) == 3
    assert model.contacts().measures.sum() == 10


def test_voxel_generation():
    from kanapy.analysis.grain_statistics import native_target
    target = native_target([.15, 0, 4], [.2, 0, 1.3], [1., .1], (2, 5), (1, 2))
    result = generate(target, domain=Domain.cube(8), options=Options((10, 10, 10), 0), seed=22)
    assert result.labels.shape == (10, 10, 10)
    assert result.grain_table().volumes.sum() == pytest.approx(512)


def test_unbounded_input_is_not_silently_truncated():
    from kanapy.analysis.grain_statistics import native_target
    target = native_target([.15, 0, 4], [.2, 0, 1.3], [1., .1])
    with pytest.raises(ValueError, match='finite diameter_bounds'):
        generate(target, domain=Domain.cube(8))
