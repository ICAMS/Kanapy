"""Shared profile and volume measurements, with native physical moments."""
from dataclasses import dataclass, replace

import numpy as np

from .._contracts import Contacts, LabelMap2D
from .topology import grain_neighborhoods
from .correlation import Correlations, two_point


@dataclass
class Report:
    """Rows include censored profiles. Use selected for distribution estimates.

    Measures are physical areas or volumes. Planar centroids and covariances
    use local row/column coordinates relative to the window corner. Native
    coordinates use xyz. Tilt is axial in radians in the first two axes.
    """
    dimension: int
    unit: str
    ids: np.ndarray
    phase_ids: np.ndarray | None
    measures: np.ndarray
    centroids: np.ndarray
    covariances: np.ndarray
    diameter: np.ndarray
    aspect: np.ndarray
    tilt: np.ndarray
    degrees: np.ndarray
    selected: np.ndarray
    contacts: Contacts
    topology: dict
    image: LabelMap2D | None = None
    correlations: Correlations | None = None


@dataclass
class Plan2D:
    """Use one measured window, including its validity mask, across sections.

    min_pixels and censor restrict focal rows in distributions and inference.
    Contacts and pair counts continue to use all valid pixels.
    """
    window: LabelMap2D
    censor: str = 'frame_or_mask'
    two_point: tuple = ()
    lags: tuple | None = None
    method: str = 'direct'
    min_pixels: int = 1

    @classmethod
    def from_map(cls, image, **kwargs):
        """Create a measurement plan from a reference map.

        Parameters
        ----------
        image : LabelMap2D
            Calibrated planar labels and validity mask.
        **kwargs : object
            Plan options including censoring, minimum pixels and correlation lags.

        Returns
        -------
        Plan2D
            Plan using the map geometry and validity mask.
        """
        return cls(image, **kwargs)

    def __post_init__(self):
        """Validate profile selection and prepare the requested correlation lags.

        Returns
        -------
        None
            Sets ``lags`` to zero and axial pixel offsets if no lags were supplied.
        """
        if not isinstance(self.min_pixels, (int, np.integer)) or self.min_pixels < 1:
            raise ValueError('min_pixels must be a positive integer')
        if self.censor not in ('frame_or_mask', 'none'):
            raise ValueError('Expected frame_or_mask or none')
        if self.lags is None:
            # At most 32 axis-aligned lags per direction for large maps.
            self.lags = [(0, 0)]
            for axis, n in enumerate(self.window.labels.shape):
                for i in np.linspace(1, n-1, min(n-1, 32), dtype=int):
                    self.lags.append((i, 0) if axis == 0 else (0, i))

    def fit(self, domain):
        """Centre-crop the observation to whole pixels fitting an axis-aligned RVE.

        Use measure(fitted.window, plan=fitted) for the corresponding reference.
        Preserve the original spacing, mask, phase data, lags and selection rules.
        The section itself starts at the lower domain corner as usual.

        Parameters
        ----------
        domain : Domain
            Simulation box with size, origin, length unit and periodicity.

        Returns
        -------
        Plan2D
            New plan with the centred crop and original pixel pitch.
        """
        w = self.window
        if w.unit != domain.unit:
            raise ValueError('Window and RVE units differ')
        if not np.all(np.isin(w.basis, [0., 1.])):
            raise ValueError('Plan.fit requires positive coordinate axes. '
                             'Place oblique windows explicitly with sections(origin=...).')
        shape = np.array(w.labels.shape)
        extent = (w.basis @ domain.size)/w.spacing
        size = np.minimum(shape, np.floor(extent+1e-12*extent)).astype(int)
        if np.any(size < 1):
            raise ValueError('RVE cannot accommodate one whole pixel')
        start = (shape-size)//2
        crop = tuple(slice(i, i+n) for i, n in zip(start, size))
        if not w.valid[crop].any():
            raise ValueError('No valid pixels in the central crop')
        phases = None if w.phase_ids is None else w.phase_ids[crop]
        origin = w.origin+(start*w.spacing) @ w.basis
        window = LabelMap2D(w.labels[crop], phases, w.valid[crop], w.spacing, origin,
                            w.basis, w.unit, w.parent_ids)
        return replace(self, window=window)

    def check(self, image):
        """Check the unit, grid geometry and mask against this plan.

        Parameters
        ----------
        image : LabelMap2D
            Calibrated planar labels and validity mask.

        Returns
        -------
        None
            Successful validation leaves the inputs unchanged.
        """
        w = self.window
        if (image.unit != w.unit or image.labels.shape != w.labels.shape
                or not np.allclose(image.basis, w.basis)
                or not np.allclose(image.spacing, w.spacing)
                or not np.array_equal(image.valid, w.valid)):
            raise ValueError('Measurement plan and map geometry or mask disagree')


def _shape(cov):
    """Extract aspect ratio and projected tilt from second moments.

    Parameters
    ----------
    cov : ndarray
        Positive definite spatial covariance tensors.

    Returns
    -------
    tuple
        Major/minor ratios and axial xy tilts in radians, with NaN for unresolved axes.
    """
    eigenvalues, vectors = np.linalg.eigh(cov)
    if (eigenvalues[:, 0] <= 0).any():
        raise ValueError('Expected positive definite spatial moments')
    axis = vectors[:, :2, -1]
    tilt = np.arctan2(axis[:, 1], axis[:, 0]) % np.pi
    degenerate = (1-eigenvalues[:, -2]/eigenvalues[:, -1] < 1.e-3)
    tilt[degenerate | (np.sum(axis*axis, axis=1) < 1.e-4)] = np.nan
    return np.sqrt(eigenvalues[:, -1]/eigenvalues[:, 0]), tilt


def _profiles(image):
    """Split disconnected regions into side-connected profiles.

    Parameters
    ----------
    image : LabelMap2D
        Calibrated planar labels and validity mask.

    Returns
    -------
    tuple
        Relabelled profiles with parent mapping, profile IDs and phase IDs.
    """
    from skimage.measure import label

    # Split by side connectivity. Preserve parent identity across the mask.
    labels = label(np.where(image.valid, image.labels, 0), connectivity=1)
    ids, first = np.unique(labels[image.valid], return_index=True)
    source = image.labels[image.valid][first]
    parents = image.parent_ids or {}
    mapping = {int(i): int(parents.get(g, g)) for i, g in zip(ids, source)}
    profiles = LabelMap2D(labels, image.phase_ids, image.valid, image.spacing,
                          image.origin, image.basis, image.unit, mapping)
    phase = None
    if image.phase_ids is not None:
        phase = image.phase_ids[image.valid][first]
        if np.any(phase[labels[image.valid]-1] != image.phase_ids[image.valid]):
            raise ValueError('Each profile must belong to one phase')
    return profiles, ids, phase


def _planar(image, plan):
    """Measure profiles under one window and selection policy.

    Parameters
    ----------
    image : LabelMap2D
        Calibrated planar labels and validity mask.
    plan : Plan2D
        Window, censoring, minimum profile size and pair statistics.

    Returns
    -------
    Report
        Profile areas, moments, neighbourhoods and requested pair statistics.
    """
    plan.check(image)
    if not np.any(image.valid):
        raise ValueError('No valid pixels')
    profiles, ids, phase = _profiles(image)
    labels = profiles.labels
    coords = (np.argwhere(image.valid)+.5)*image.spacing
    row = labels[image.valid]-1
    counts = np.bincount(row)
    area = counts*np.prod(image.spacing)
    center = np.zeros((len(ids), 2))
    np.add.at(center, row, coords)
    center /= counts[:, None]
    delta = coords-center[row]
    cov = np.zeros((len(ids), 2, 2))
    np.add.at(cov, row, delta[:, :, None]*delta[:, None, :])
    cov = cov/counts[:, None, None] + np.diag(image.spacing**2/12)
    aspect, tilt = _shape(cov)
    topology = grain_neighborhoods(labels, *image.spacing)
    topology['junction_density'] = {k: v/area.sum() for k, v in topology['junction_counts'].items()}
    edges = topology['contact_length']
    contacts = Contacts(np.array(list(edges), dtype=int).reshape(-1, 2), list(edges.values()))
    degrees = np.array([topology['degree'][g] for g in ids])
    selected = counts >= plan.min_pixels
    topology['censor'] = plan.censor
    topology['min_pixels'] = int(plan.min_pixels)
    if plan.censor == 'frame_or_mask':
        selected &= ~np.isin(ids, topology['censored'])
    curves = None
    if plan.two_point:
        phases = None
        if 'phase' in plan.two_point and plan.window.phase_ids is not None and phase is not None:
            phases = np.union1d(plan.window.phase_ids[plan.window.valid], phase)
        curves = two_point(profiles, plan.lags, kinds=plan.two_point, phases=phases, method=plan.method)
    return Report(2, image.unit, ids, phase, area, center, cov, np.sqrt(4*area/np.pi),
                  aspect, tilt, degrees, selected, contacts, topology, profiles, curves)


def measure(source, *, plan=None):
    """Measure a calibrated label map or a native provider of grain moments.

    Parameters
    ----------
    source : object
        Calibrated label map or RVE providing grain moments and contacts.
    plan : Plan2D, optional
        Window, censoring, minimum profile size and pair statistics.

    Returns
    -------
    Report
        Physical grain or profile measurements and selection mask.
    """
    if isinstance(source, LabelMap2D):
        return _planar(source, plan or Plan2D.from_map(source))
    if plan is not None:
        raise ValueError('Use sections to apply a 2D plan to a 3D RVE')
    table, contacts = source.grain_table(), source.contacts()
    aspect, tilt = _shape(table.covariances)
    neighbors = {g: set() for g in table.ids}
    multiplicity = dict.fromkeys(table.ids, 0)
    for a, b in contacts.pairs:
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
        multiplicity[a] += 1
        multiplicity[b] += 1
    winding_ids = getattr(source, 'winding_ids', None)
    topology = dict(neighbors=neighbors, contacts_per_grain=multiplicity,
                    estimator=type(source).__name__,
                    winding_ids=np.empty(0, int) if winding_ids is None else winding_ids,
                    area_density=contacts.measures.sum()/table.volumes.sum())
    degrees = np.array([len(neighbors[g]) for g in table.ids])
    return Report(3, table.unit, table.ids, table.phase_ids, table.volumes, table.centroids,
                  table.covariances, np.cbrt(6*table.volumes/np.pi), aspect, tilt, degrees,
                  np.ones(len(degrees), bool), contacts, topology)


def sections(rve, *, plan, offsets_um, origin=None, tile=False):
    """Measure parallel windows sampled at pixel centres in the plan's basis.

    The default corner is the lower RVE corner. Supply origin in domain
    coordinates to position an oblique plane. Positive offsets in micrometres
    follow the cross product of row and column directions. Larger windows
    require explicit periodic tiling. Profile contacts always use finite windows.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    plan : Plan2D
        Window, censoring, minimum profile size and pair statistics.
    offsets_um : array_like
        Signed plane offsets in micrometres from the reference corner.
    origin : array_like, optional
        Reference xyz corner in domain units.
    tile : bool, optional
        Repeat a periodic RVE to cover the observation window.

    Returns
    -------
    tuple
        One planar report per offset, in input order.
    """
    domain = rve.domain
    w = plan.window
    if domain.unit != w.unit:
        raise ValueError('Window and RVE units differ')
    if tile and not domain.periodic:
        raise ValueError('Tiling requires a periodic RVE')
    corner = domain.origin if origin is None else np.asarray(origin, float)
    if corner.shape != (3,) or not np.isfinite(corner).all():
        raise ValueError('Expected a finite xyz corner')
    offsets = np.asarray(offsets_um, float)
    if offsets.ndim != 1 or not offsets.size or not np.isfinite(offsets).all():
        raise ValueError('Expected finite section offsets')
    normal = np.cross(*w.basis)
    shape = np.array(w.labels.shape)
    grid = (np.indices(shape).reshape(2, -1).T+.5)*w.spacing @ w.basis
    corners = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])*(shape*w.spacing) @ w.basis
    table = rve.grain_table()
    lookup = dict(zip(table.ids, table.phase_ids))
    reports = []
    for z in offsets*{'um': 1., 'mm': 1e-3, 'm': 1e-6}[domain.unit]:
        base = corner+z*normal
        rel = (corners+base-domain.origin)/domain.size
        if not tile and (np.any(rel < -1e-12) or np.any(rel > 1+1e-12)):
            raise ValueError('Window exceeds RVE. Check offsets and origin, use '
                             'plan.fit(rve.domain) for a smaller window or tile=True '
                             'for a periodic RVE.')
        points = grid+base
        if tile:
            points = domain.origin+np.mod(points-domain.origin, domain.size)
        labels = np.asarray(rve.sample_labels(points)).reshape(shape)
        ids, index = np.unique(labels, return_inverse=True)
        phases = np.array([lookup[g] for g in ids])[index.ravel()].reshape(shape)
        image = LabelMap2D(labels, phases, w.valid, w.spacing, base, w.basis, w.unit)
        reports.append(measure(image, plan=plan))
    return tuple(reports)
