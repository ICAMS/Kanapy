"""MiMeDat reference-state export from native grids and sampled FE models.

The pinned module v1.0.0 requires time_point. Also emit time for earlier
readers. Angles are Bunge triples in the assignment's unit. Keep this unit
and domain.unit in the enclosing dataset, outside the closed grid object.
"""
from functools import lru_cache
from importlib.resources import files
import json
from numbers import Real

import numpy as np


@lru_cache(maxsize=1)
def _validator():
    """Load the MiMeDat microstructure schema.

    Returns
    -------
    Draft202012Validator
        Validator compiled from the bundled microstructure schema.
    """
    from jsonschema import Draft202012Validator
    schema = json.loads(files(__package__).joinpath('Microstructure_Module.json').read_text('utf8'))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate(states):
    """Check schema and reference-grid consistency for Kanapy snapshot arrays.

    Parameters
    ----------
    states : list
        Snapshot records with grid, grain and voxel data.

    Returns
    -------
    None
        Successful validation leaves the inputs unchanged.
    """
    error = next(_validator().iter_errors(states), None)
    if error is not None:
        raise ValueError(f'{error.json_path}: {error.message}')
    if not states:
        raise ValueError('Expected at least one snapshot')
    json.dumps(states, allow_nan=False)
    previous = -1.
    for state in states:
        time = state['time_point']
        if time <= previous or state.get('time') != time:
            raise ValueError('Expected matching time and time_point in increasing order')
        previous = time
        grid = state['grid']
        if grid['status'] != 'undeformed':
            raise ValueError('Only undeformed grids are supported')
        h = np.asarray(grid['grid_spacing'])
        shape = np.asarray(grid['grid_size']) / h
        if not np.allclose(shape, np.rint(shape), rtol=1e-12, atol=0):
            raise ValueError('Grid size must be an integral multiple of spacing')
        shape = np.rint(shape).astype(int)
        voxels = state['voxels']
        if (len(voxels) != np.prod(shape) or
                len({v['voxel_id'] for v in voxels}) != len(voxels)):
            raise ValueError('Incomplete grid or duplicate voxel IDs')
        index = np.array([v['voxel_index'] for v in voxels])
        if (np.any(index > shape) or len(np.unique(index, axis=0)) != len(voxels)):
            raise ValueError('Duplicate or out-of-range voxel index')
        origins = np.array([v['centroid_coordinates'] for v in voxels]) - (index-.5)*h
        if not np.allclose(origins, origins[0], rtol=1e-12, atol=h*1e-9):
            raise ValueError('Inconsistent voxel centroids')
        grains = state.get('grains', [])
        phases = {g['grain_id']: g['phase_id'] for g in grains}
        if not grains or len(phases) != len(grains):
            raise ValueError('Missing or duplicate grain IDs')
        volume = h.prod()
        counts = dict.fromkeys(phases, 0)
        for v in voxels:
            gid = v.get('grain_id')
            if phases.get(gid) != v['phase_id']:
                raise ValueError(f'Unknown grain or phase mismatch at voxel {v["voxel_id"]}')
            counts[gid] += 1
            if 'voxel_volume' in v and not np.isclose(v['voxel_volume'], volume, rtol=1e-9, atol=0):
                raise ValueError('Inconsistent voxel volume')
        for g in grains:
            expected = counts[g['grain_id']]*volume
            if not expected or not np.isclose(g.get('grain_volume', expected), expected, rtol=1e-9, atol=0):
                raise ValueError('Inconsistent sampled grain volume')


def snapshots(rve, *, time, shape=None, orientations=None, voxel_orientations=None):
    """Build one undeformed snapshot. Explicit shape is required for a tet RVE.

    Voxels are numbered from one in xyz C order. Optional local rotations
    have shape ``(*shape, 3)`` in the same angle convention as grain assignments.
    Use validate() on serialized arrays for the full offline schema audit.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    time : float
        Physical time assigned to the snapshot.
    shape : array_like, optional
        Numbers of grid cells along x, y and z.
    orientations : OrientationAssignment, optional
        Grain orientations indexed by grain and phase ID.
    voxel_orientations : ndarray, optional
        Per-voxel Euler triplets on the sampling grid.

    Returns
    -------
    list
        Single validated snapshot with calibrated grid and indexed grain records.
    """
    if isinstance(time, bool) or not isinstance(time, Real) or not np.isfinite(time) or time < 0:
        raise ValueError('Expected nonnegative finite time')
    table = rve.grain_table()
    assignment = orientations if orientations is not None else rve.orientations
    if assignment is None:
        raise ValueError(f'Missing orientations for grains {table.ids.tolist()}')
    angles = assignment.aligned(table)
    domain = rve.domain
    native_labels = getattr(rve, 'labels', None)
    if shape is None:
        if native_labels is None:
            raise ValueError('Set shape for tet sampling')
        shape = native_labels.shape
    spacing = domain.spacing(shape)
    shape = tuple(map(int, shape))
    if native_labels is not None and shape == native_labels.shape:
        labels = native_labels
    elif hasattr(rve, 'sample_grid'):
        labels = rve.sample_grid(shape)
    else:
        points = domain.origin + (np.moveaxis(np.indices(shape), 0, -1)+.5)*spacing
        labels = rve.sample_labels(points)
    labels = np.asarray(labels)
    if labels.shape != shape or labels.dtype.kind not in 'iu':
        raise ValueError('Expected an xyz grid of integer grain IDs')
    ids, counts = np.unique(labels, return_counts=True)
    lost = ~np.isin(table.ids, ids)
    if lost.any():
        raise ValueError(f'Sampling lost grains {table.ids[lost].tolist()} with volume '
                         f'{table.volumes[lost].sum()} {domain.unit}^3. Refine the grid.')
    if len(ids) != len(table.ids):
        raise ValueError('Unknown grain ID on sampled grid')
    if voxel_orientations is not None:
        local = np.asarray(voxel_orientations, dtype=float)
        if local.shape != shape+(3,) or not np.isfinite(local).all():
            raise ValueError('Expected one finite Euler triple per sampled voxel')
    volume = float(spacing.prod())
    row = {int(g): i for i, g in enumerate(table.ids)}
    grains = [dict(grain_id=int(g), phase_id=int(table.phase_ids[row[g]]),
                   grain_volume=float(n*volume), orientation=angles[row[g]].tolist())
              for g, n in zip(ids, counts)]
    voxels = []
    for i, index in enumerate(np.ndindex(shape), 1):
        gid = int(labels[index])
        ori = angles[row[gid]] if voxel_orientations is None else local[index]
        voxels.append(dict(voxel_id=i, grain_id=gid, phase_id=int(table.phase_ids[row[gid]]),
                           voxel_index=[a+1 for a in index], voxel_volume=volume,
                           centroid_coordinates=(domain.origin+(np.array(index)+.5)*spacing).tolist(),
                           orientation=ori.tolist()))
    grid = dict(status='undeformed', grid_size=domain.size.tolist(), grid_spacing=spacing.tolist())
    return [dict(time=float(time), time_point=float(time), grid=grid, grains=grains, voxels=voxels)]
