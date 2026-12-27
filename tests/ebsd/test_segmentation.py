"""Physical calibration and segmentation independent of optional file readers."""
import numpy as np
import pytest

from kanapy import OrientationField, ebsd


class Stub:
    """Triclinic synthetic data with no symmetry reduction."""
    def misorientation(self, a, b, symmetry):
        assert symmetry in ('alpha', 'beta')
        return 2*np.arccos(np.clip(abs(np.sum(a*b, axis=-1)), 0, 1))


def field(phases, degrees=None):
    phases = np.asarray(phases)
    angles = np.zeros(len(phases)) if degrees is None else np.deg2rad(degrees)/2
    q = np.zeros((len(phases), 4))
    q[:, 0], q[:, 3] = np.cos(angles), np.sin(angles)
    return OrientationField(q, phases, {0: 'alpha', 7: 'beta'}, phases >= 0)


def test_calibrated_reordering_and_local_angle():
    xy = [[13, 20], [10, 20], [10, 22], [13, 22], [16, 20], [16, 22]]
    scan = ebsd.from_samples(xy, field([0]*6, [4, 0, 0, 4, 11, 11]), spacing=(3, 2))
    rec = ebsd.segment(scan, backend=Stub())
    np.testing.assert_array_equal(rec.source_indices, [[1, 2], [0, 3], [4, 5]])
    np.testing.assert_array_equal(rec.labels.labels, [[1, 1], [1, 1], [2, 2]])
    np.testing.assert_allclose(rec.labels.origin, [8.5, 19, 0])
    np.testing.assert_allclose(rec.labels.spacing, [3, 2])
    np.testing.assert_array_equal(rec.labels.basis, np.eye(3)[:2])
    assert ebsd.segment(scan, backend=Stub(), misorientation_deg=8).labels.labels.max() == 1


def test_phase_zero_mask_and_donor_provenance():
    xy = np.indices((3, 2)).reshape(2, -1).T
    scan = ebsd.from_samples(xy, field([0, 0, 7, -1, 0, 0]), spacing=(1, 1))
    rec = ebsd.segment(scan, backend=Stub())
    np.testing.assert_array_equal(rec.labels.labels, [[1, 1], [2, 0], [3, 3]])
    clean = ebsd.segment(scan, backend=Stub(), min_phase_fraction=.2)
    np.testing.assert_array_equal(clean.labels.labels, [[1, 1], [1, 0], [1, 1]])
    assert clean.source_indices[1, 0] in (0, 4)
    assert clean.source_indices[1, 1] == 3
    assert scan.orientations.phase_ids[2] == 7
    assert not clean.labels.valid[1, 1]
    with pytest.raises(ValueError, match='No phase'):
        ebsd.segment(scan, backend=Stub(), min_phase_fraction=.9)


def test_diagonals_do_not_connect_and_empty_map():
    xy = np.indices((2, 2)).reshape(2, -1).T
    for phases in ([0, 7, 7, 0], [7, 0, 0, 7]):
        rec = ebsd.segment(ebsd.from_samples(xy, field(phases), spacing=(1, 1)), backend=Stub())
        np.testing.assert_array_equal(rec.labels.labels, [[1, 2], [3, 4]])
    empty = ebsd.from_samples(xy, field([-1]*4), spacing=(1, 1))
    assert not ebsd.segment(empty, backend=Stub()).labels.valid.any()


def test_hex_preserves_measurement_for_each_pixel():
    xy = np.array([[0, 0], [2, 0], [4, 0], [1, 1.5], [3, 1.5]])
    scan = ebsd.from_samples(xy, field([0, 0, 7, -1, 7]), spacing=(2, 1.5), lattice='hex',
                             hex_grid_target_spacing=1.)
    rec = ebsd.segment(scan, backend=Stub())
    assert rec.labels.labels.shape == (5, 2)
    assert rec.source_indices[1, 1] == 3
    assert not rec.labels.valid[1, 1]
    assert rec.source_indices[3, 1] == 4
    np.testing.assert_array_equal(rec.labels.valid, scan.orientations.valid[rec.source_indices])
    assert len(scan.orientations.phase_ids) == 5
    with pytest.raises(ValueError, match='rectangular'):
        ebsd.from_samples(xy, scan.orientations, spacing=(2, 1.5))
