"""Cross-module IDs and units checked without generator dependencies."""
from hashlib import sha256
from importlib.resources import files
import json

from jsonschema import Draft202012Validator
import numpy as np
import pytest


def test_shuffled_grain_assignment():
    from kanapy._contracts import GrainTable, OrientationAssignment
    table = GrainTable([73, 11], [0, 4], [72, 144], np.ones((2, 3)),
                       np.stack((np.eye(3), np.eye(3))))
    rotations = [[.1, .2, .3], [.8, .2, .5]]
    assignment = OrientationAssignment([11, 73], [4, 0], rotations)
    np.testing.assert_array_equal(assignment.aligned(table), rotations[::-1])
    for ids, phases in (([11, 73], [0, 4]), ([73, 73], [4, 0]), ([11, 74], [4, 0])):
        with pytest.raises(ValueError):
            OrientationAssignment(ids, phases, rotations).aligned(table)


def test_pinned_schema_and_required_fields():
    raw = files('kanapy.interchange').joinpath('Microstructure_Module.json').read_bytes()
    assert sha256(raw).hexdigest() == 'd4a5f193f657c3c2c0c6cd0477fb35b9cca68ca36a7f87d4f1b2e97e809ba0e6'
    schema = json.loads(raw)
    Draft202012Validator.check_schema(schema)
    record = schema['items']
    assert {'time_point', 'grid', 'voxels'} <= set(record['required'])
    assert {'phase_id', 'orientation'} <= set(record['properties']['voxels']['items']['required'])
