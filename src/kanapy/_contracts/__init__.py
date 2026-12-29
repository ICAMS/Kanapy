"""Backend-independent scientific records. All spatial axes follow xyz order."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from ..core.api import Microstructure
    from ..tet.gb_morphing import MorphResult


def _array(value, shape, *, integer=False, minimum=None):
    """Validate shape, type and finiteness before copying an array.

    Parameters
    ----------
    value : array_like
        Input values to validate.
    shape : tuple
        Required array dimensions.
    integer : bool, optional
        Require integer entries.
    minimum : float, optional
        Inclusive lower limit for each entry.

    Returns
    -------
    ndarray
        Read-only copy in the contract's numeric dtype.
    """
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in ('iu' if integer else 'iuf'):
        raise ValueError(f'Expected numeric array of shape {shape}, got {a.shape}')
    if not np.isfinite(a).all() or (minimum is not None and np.any(a < minimum)):
        raise ValueError('Nonfinite or out-of-range values')
    if integer and a.size and int(a.max()) > np.iinfo(np.int64).max:
        raise ValueError('Integer out of range')
    a = a.astype(np.int64 if integer else float, copy=True)
    a.setflags(write=False)
    return a


def _unit(value):
    """Normalize the length unit.

    Parameters
    ----------
    value : str
        Length symbol in micrometres, millimetres or metres.

    Returns
    -------
    str
        Canonical length symbol, using um for micrometres.
    """
    if value not in ('µm', 'um', 'mm', 'm'):
        raise ValueError('Length unit must be um, mm or m')
    return 'um' if value == 'µm' else value


@dataclass(eq=False)
class Domain:
    """Axis-aligned RVE extent. Periodicity applies to all axes together."""
    size: np.ndarray
    origin: tuple = (0., 0., 0.)
    unit: str = 'um'
    periodic: bool = False

    def __post_init__(self):
        """Validate the domain dimensions, origin, length unit and periodicity.

        Returns
        -------
        None
            Stores normalized size, origin, periodic flags and unit on the domain.
        """
        self.size = _array(self.size, (3,))
        self.origin = _array(self.origin, (3,))
        self.unit = _unit(self.unit)
        if np.any(self.size <= 0) or not isinstance(self.periodic, (bool, np.bool_)):
            raise ValueError('Expected positive lengths and boolean periodicity')
        self.periodic = bool(self.periodic)

    @classmethod
    def cube(cls, length, **kwargs):
        """Create a cubic simulation domain.

        Parameters
        ----------
        length : float
            Positive cube side length in domain units.
        **kwargs : object
            Additional Domain arguments such as origin, unit and periodicity.

        Returns
        -------
        Domain
            Cubic domain with equal side lengths.
        """
        return cls([length]*3, **kwargs)

    def spacing(self, shape):
        """Calculate voxel spacing for a regular grid.

        Parameters
        ----------
        shape : array_like
            Positive voxel counts along x, y and z.

        Returns
        -------
        ndarray
            Physical voxel widths along the three axes.
        """
        return self.size/_array(shape, (3,), integer=True, minimum=1)


def _identity(ids, phases):
    """Check the correspondence between grain and phase identifiers.

    Parameters
    ----------
    ids : array_like
        Grain identifiers.
    phases : array_like
        Phase identifier for each grain.

    Returns
    -------
    tuple
        Validated grain and phase ID arrays in input order.
    """
    n = np.asarray(ids).size
    ids = _array(ids, (n,), integer=True, minimum=1)
    if not n or np.unique(ids).size != n:
        raise ValueError('Expected nonempty unique grain IDs')
    return ids, _array(phases, (n,), integer=True, minimum=0)


@dataclass(eq=False)
class GrainTable:
    """One row per physical grain, with volume-normalized central moments."""
    ids: np.ndarray
    phase_ids: np.ndarray
    volumes: np.ndarray
    centroids: np.ndarray
    covariances: np.ndarray
    unit: str = 'um'

    def __post_init__(self):
        """Validate grain identifiers, volumes and spatial moments.

        Returns
        -------
        None
            Stores validated IDs, phase IDs, volumes, centroids, covariances and unit on the
            grain table.
        """
        self.ids, self.phase_ids = _identity(self.ids, self.phase_ids)
        n = len(self.ids)
        self.unit = _unit(self.unit)
        self.volumes = _array(self.volumes, (n,))
        self.centroids = _array(self.centroids, (n, 3))
        self.covariances = _array(self.covariances, (n, 3, 3))
        if np.any(self.volumes <= 0):
            raise ValueError('Grain volumes must be positive')
        if not np.allclose(self.covariances, self.covariances.transpose(0, 2, 1)):
            raise ValueError('Covariance tensors must be symmetric')


@dataclass(eq=False)
class Contacts:
    """Interface areas and integer image shifts from first to second grain."""
    pairs: np.ndarray
    measures: np.ndarray
    shifts: np.ndarray | None = None

    def __post_init__(self):
        """Validate contact pairs, interface measures and periodic image offsets.

        Returns
        -------
        None
            Stores validated grain pairs, interface measures and image shifts on the contact
            table.
        """
        n = np.asarray(self.measures).size
        self.pairs = _array(self.pairs, (n, 2), integer=True, minimum=1)
        self.measures = _array(self.measures, (n,))
        if np.any(self.measures <= 0):
            raise ValueError('Contact areas must be positive')
        if self.shifts is None:
            self.shifts = np.zeros((n, 3), dtype=int)
        self.shifts = _array(self.shifts, (n, 3), integer=True)


@dataclass(eq=False)
class OrientationAssignment:
    """Bunge Euler triples keyed by physical grain ID with a phase cross-check."""
    ids: np.ndarray
    phase_ids: np.ndarray
    euler: np.ndarray
    unit: str = 'rad'

    def __post_init__(self):
        """Check one Euler angle triplet per assigned grain.

        Returns
        -------
        None
            Stores validated grain and phase IDs and Euler angles on the orientation table.
        """
        self.ids, self.phase_ids = _identity(self.ids, self.phase_ids)
        self.euler = _array(self.euler, (len(self.ids), 3))
        if self.unit not in ('rad', 'deg'):
            raise ValueError('Angle unit must be rad or deg')

    def aligned(self, table):
        """Return angles in table order, preserving the assignment angle unit.

        Parameters
        ----------
        table : GrainTable
            Grain and phase IDs in the requested order.

        Returns
        -------
        ndarray
            Euler angle rows reordered to match the table.
        """
        index = {g: i for i, g in enumerate(self.ids)}
        different = set(index).symmetric_difference(table.ids)
        if different:
            raise ValueError(f'Orientation grain IDs differ at {sorted(different)}')
        rows = [index[g] for g in table.ids]
        mismatch = self.phase_ids[rows] != table.phase_ids
        if mismatch.any():
            raise ValueError(f'Orientation phase mismatch for grains {table.ids[mismatch]}')
        return self.euler[rows]


class RVE(Protocol):
    """Public data fields of both native models, including optional backend data."""
    domain: Domain
    grain_ids: np.ndarray
    phases: dict
    orientations: OrientationAssignment | None
    time: float | None
    metadata: dict
    result: "MorphResult | None"
    microstructure: "Microstructure | None"
    points: np.ndarray | None
    tets: np.ndarray | None
    master: np.ndarray | None
    shifts: np.ndarray | None
    labels: np.ndarray | None
    spacing: np.ndarray | None
    winding_ids: np.ndarray | None

    def grain_table(self) -> GrainTable:
        """Measure each grain in physical coordinates.

        Returns
        -------
        GrainTable
            Grain IDs, phase IDs, volumes, centroids and covariance tensors.
        """
        ...
    def contacts(self) -> Contacts:
        """Collect contacts across shared grain interfaces.

        Returns
        -------
        Contacts
            Grain pairs, interface areas and relative lattice shifts.
        """
        ...
    def sample_labels(self, points: np.ndarray) -> np.ndarray:
        """Identify the grain containing each specimen point.

        Parameters
        ----------
        points : array_like
            Point coordinates with xyz in the final dimension.

        Returns
        -------
        ndarray
            Grain IDs with the leading dimensions of the query array.
        """
        ...


@dataclass(eq=False)
class LabelMap2D:
    """Rectangular pixels. Origin is the outer corner and basis follows row, column."""
    labels: np.ndarray
    phase_ids: np.ndarray | None = None
    valid: np.ndarray | None = None
    spacing: tuple = (1., 1.)
    origin: tuple = (0., 0., 0.)
    basis: tuple = ((1., 0., 0.), (0., 1., 0.))
    unit: str = 'um'
    parent_ids: dict | None = None

    def __post_init__(self):
        """Validate the planar grid, phase ownership and mask.

        Returns
        -------
        None
            Sets labels, phase IDs, validity mask, spacing, origin, basis and unit on the
            image.
        """
        shape = np.shape(self.labels)
        if len(shape) != 2 or not all(shape):
            raise ValueError('Expected nonempty 2D labels')
        self.labels = _array(self.labels, shape, integer=True, minimum=0)
        if self.phase_ids is not None:
            self.phase_ids = _array(self.phase_ids, shape, integer=True, minimum=0)
        valid = self.labels > 0 if self.valid is None else np.asarray(self.valid)
        if valid.shape != shape or valid.dtype.kind != 'b' or (valid & (self.labels == 0)).any():
            raise ValueError('Expected a boolean mask with positive labels at valid pixels')
        self.valid = valid.copy()
        self.spacing = _array(self.spacing, (2,))
        self.origin = _array(self.origin, (3,))
        self.basis = _array(self.basis, (2, 3))
        self.unit = _unit(self.unit)
        if (self.spacing <= 0).any() or not np.allclose(self.basis @ self.basis.T, np.eye(2)):
            raise ValueError('Expected positive spacing and orthonormal basis')


@dataclass(eq=False)
class OrientationField:
    """Scalar-first unit quaternions mapping sample to crystal, one per pixel.

    Symmetries map phase IDs to crystallographic point group names.
    Invalid pixels are excluded from orientation measurements.
    """
    quaternions: np.ndarray
    phase_ids: np.ndarray
    symmetries: dict
    valid: np.ndarray | None = None

    def __post_init__(self):
        """Validate the indexed rotations and phase symmetries.

        Returns
        -------
        None
            Sets phase IDs, quaternions and the validity mask on the scan.
        """
        q = np.asarray(self.quaternions, float)
        if q.ndim < 2 or q.shape[-1] != 4:
            raise ValueError('Expected scalar-first quaternions')
        shape = q.shape[:-1]
        if self.valid is None:
            self.valid = np.ones(shape, bool)
        valid = np.asarray(self.valid)
        if valid.shape != shape or valid.dtype.kind != 'b':
            raise ValueError('Orientation mask must match the sampling grid')
        self.valid = valid.copy()
        self.phase_ids = _array(self.phase_ids, shape, integer=True)
        if not np.allclose(np.linalg.norm(q[valid], axis=-1), 1., atol=1e-7, rtol=0):
            raise ValueError('Expected unit quaternions at valid pixels')
        if set(np.unique(self.phase_ids[valid])) - set(self.symmetries):
            raise ValueError('Missing phase symmetry')
        self.quaternions = q.copy()
