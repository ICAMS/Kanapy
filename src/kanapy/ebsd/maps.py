"""Convert indexed EBSD samples into an xy raster with source provenance."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._contracts import OrientationField


@dataclass
class Scan:
    """Original measurements plus the index of the source of each raster pixel.

    Orientations retain the measured sampling distribution for texture fitting.
    The two raster axes increase along specimen x and y, in that order. The
    origin is the lower pixel corner. The first pixel centre is half a step in.
    """
    orientations: OrientationField
    xy: np.ndarray
    source_indices: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    unit: str
    lattice: str
    phase_names: dict
    # Retain the reader's confidence indices, phase metadata and native grid.
    _loaded: object = field(default=None, repr=False)
    _path: Path | None = None
    _hex_spacing: float | None = None


def from_samples(xy, orientations, *, spacing, lattice='square', unit='um',
                 phase_names=None, hex_grid_target_spacing=None):
    """Prepare a scan from flat, scalar-first measurements at physical xy centres.

    For a staggered hexagonal scan, spacing denotes source x and y steps.
    Sample phase and rotation from the same nearest measurement on an equal-area
    square grid. Specify hex_grid_target_spacing to change that grid's density.

    Parameters
    ----------
    xy : ndarray
        Measured xy centres in acquisition order.
    orientations : OrientationField
        Rotations, indexed phases and validity mask.
    spacing : array_like
        Physical x and y sample pitch.
    lattice : str, optional
        Source lattice, square or hex.
    unit : str, optional
        Length unit of coordinates and spacing.
    phase_names : dict, optional
        Display names keyed by phase ID.
    hex_grid_target_spacing : float, optional
        Requested rectangular grid pitch for a staggered scan.

    Returns
    -------
    Scan
        Calibrated grid with an index into the original measurements at each site.
    """
    xy = np.asarray(xy, float)
    step = np.asarray(spacing, float)
    if xy.shape != (orientations.phase_ids.size, 2) or not xy.size or not np.isfinite(xy).all():
        raise ValueError('Expected finite xy centres, one per orientation')
    if orientations.phase_ids.ndim != 1:
        raise ValueError('Expected a flat orientation field')
    if step.shape != (2,) or not np.isfinite(step).all() or np.any(step <= 0):
        raise ValueError('Expected two positive source steps')
    if unit not in ('um', 'µm', 'mm', 'm'):
        raise ValueError('Unsupported scan unit')
    lower = xy.min(axis=0)
    if lattice == 'hex':
        from .hex_grid import get_equal_area_square_spacing, make_regular_grid
        from scipy.spatial import cKDTree

        pitch = hex_grid_target_spacing
        if pitch is None:
            pitch = get_equal_area_square_spacing(*step)
        if not np.isfinite(pitch) or pitch <= 0:
            raise ValueError('Expected a positive hex target spacing')
        x, _, queries = make_regular_grid(xy, dx_out=pitch, dy_out=pitch)
        indices = cKDTree(xy).query(queries)[1].reshape(x.shape).T
        step = np.full(2, pitch)
    elif lattice == 'square':
        if hex_grid_target_spacing is not None:
            raise ValueError('Hex resampling is only defined on staggered scans')
        fractional = (xy-lower)/step
        ij = np.rint(fractional).astype(int)
        shape = ij.max(axis=0)+1
        if (np.max(abs(fractional-ij)) > .05 or np.prod(shape) != len(xy)
                or len(np.unique(ij, axis=0)) != len(xy)):
            raise ValueError('Expected one measurement per rectangular grid point')
        indices = np.empty(shape, int)
        indices[tuple(ij.T)] = np.arange(len(xy))
    else:
        raise ValueError('Expected square or hex lattice')
    return Scan(orientations, xy.copy(), indices, np.r_[lower-.5*step, 0.],
                step.copy(), unit, lattice, dict(phase_names or {}))


def read(path, *, reader='orix', hex_grid_target_spacing=None):
    """Read an EBSD file with the established orix loader and ANG calibration.

    Parameters
    ----------
    path : str or pathlib.Path
        Source EBSD file.
    reader : str, optional
        Reader backend, currently orix.
    hex_grid_target_spacing : float, optional
        Requested rectangular grid pitch for a staggered scan.

    Returns
    -------
    Scan
        Loaded orientations, phases and spatial calibration retained for reconstruction.
    """
    if reader != 'orix':
        raise ValueError(f'Unsupported EBSD reader {reader!r}')
    from .io import EBSDDataLoader

    data = EBSDDataLoader().load(str(path))
    m = data.emap
    phases = np.asarray(m.phase_id).ravel()
    q = np.asarray(m.rotations.data)
    if q.shape != (len(phases), 4):
        raise ValueError('Expected one rotation per EBSD pixel')
    valid = (phases >= 0) & np.isfinite(q).all(axis=1) & (np.linalg.norm(q, axis=1) > 0)
    names, symmetries = {}, {}
    for pid in m.phases.ids:
        if pid < 0:
            continue
        phase = m.phases[pid]
        names[int(pid)] = phase.name
        if phase.point_group is not None:
            symmetries[int(pid)] = phase.point_group.name
    orientations = OrientationField(q, phases, symmetries, valid)
    hexagonal = ('hex' in data.source_grid.lower() if data.source_grid else data.hex_grid)
    scan = from_samples(np.column_stack((m.x, m.y)), orientations,
                        spacing=(data.source_xstep or data.dx, data.source_ystep or data.dy),
                        lattice='hex' if hexagonal else 'square', unit=m.scan_unit,
                        phase_names=names, hex_grid_target_spacing=hex_grid_target_spacing)
    scan._loaded = data
    scan._path = Path(path)
    scan._hex_spacing = hex_grid_target_spacing
    return scan
