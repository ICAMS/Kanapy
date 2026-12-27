"""Pinned schema and physically meaningful snapshot checks."""
import hashlib
from importlib.resources import files
import json

import numpy as np
import pytest

from kanapy._contracts import Domain, OrientationAssignment
from kanapy.interchange.mimedat import snapshots, validate
from kanapy.voxel import VoxelRVE


def _model():
    labels = np.array([[[9, 3, 9]], [[3, 9, 9]]])
    assignment = OrientationAssignment([9, 3], [0, 2], [[1, 2, 3], [.1, .2, .3]])
    return VoxelRVE(labels, Domain([2, 5, 6], origin=[-1, 0, 3]), {9: 0, 3: 2}, assignment)


def test_pinned_schema_and_two_states():
    schema = files('kanapy.interchange').joinpath('Microstructure_Module.json').read_bytes()
    assert hashlib.sha256(schema).hexdigest() == 'd4a5f193f657c3c2c0c6cd0477fb35b9cca68ca36a7f87d4f1b2e97e809ba0e6'
    model = _model()
    first = snapshots(model, time=0)
    local = np.full((2, 1, 3, 3), .7)
    second = snapshots(model, time=.5, voxel_orientations=local)
    validate(json.loads(json.dumps(first + second)))
    assert first[0]['grid']['grid_spacing'] == [1, 5, 2]
    assert [g['grain_volume'] for g in first[0]['grains']] == [20, 40]
    cell = first[0]['voxels'][1]
    assert cell['voxel_index'] == [1, 1, 2]
    assert cell['centroid_coordinates'] == [-.5, 2.5, 6]
    assert cell['orientation'] == [.1, .2, .3]
    assert second[0]['voxels'][1]['orientation'] == [.7]*3
    with pytest.raises(ValueError):
        validate(second + first)


@pytest.mark.parametrize('bad', [
    {'voxel_id': 2}, {'phase_id': 1}, {'grain_id': 7}, {'voxel_volume': .01},
    {'centroid_coordinates': [1, 2, 3]}, {'voxel_index': [1, 1, 2]}, {'orientation': [0, 1]},
])
def test_bad_cells(bad):
    states = snapshots(_model(), time=0.)
    states[0]['voxels'][0].update(bad)
    with pytest.raises(ValueError):
        validate(states)


def test_missing_orientation_or_lost_grain():
    model = _model()
    with pytest.raises(ValueError, match='lost grains'):
        snapshots(model, time=0., shape=(1, 1, 1))
    model.orientations = None
    with pytest.raises(ValueError, match='orientations'):
        snapshots(model, time=0.)
