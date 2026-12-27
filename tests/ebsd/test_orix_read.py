"""Optional real-map smoke test, including parity with the legacy local graph."""
from pathlib import Path

import numpy as np
import pytest


def test_316l_graph_parity():
    pytest.importorskip('orix')
    from kanapy import ebsd
    from kanapy.texture import find_similar_regions_by_misorientation
    from orix.quaternion.symmetry import Oh

    path = Path(__file__).resolve().parents[2]/'examples/fixtures/ebsd_316L_500x500.ang'
    scan = ebsd.read(path)
    assert scan.phase_names == {0: 'Iron fcc'}
    np.testing.assert_allclose(scan.spacing, [2.961, 2.961])
    rec = ebsd.segment(scan, misorientation_deg=5)
    assert rec.labels.labels.shape == (169, 169)
    labels, n = find_similar_regions_by_misorientation(
        scan.orientations.quaternions[scan.source_indices], rec.labels.valid, Oh)
    assert n == 1372
    np.testing.assert_array_equal(rec.labels.labels, labels)
