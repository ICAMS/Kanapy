"""Validated, number-weighted grain geometry in micrometres and radians."""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import NamedTuple
import warnings

import numpy as np

from .grain_statistics import _interval, _lognormal_quantile, _mass, ebsd_target, native_target


class LogNormal(NamedTuple):
    """Shifted lognormal law in the same order as Kanapy's fitted parameters."""
    log_std: float
    location: float
    scale: float


class AxialTilt(NamedTuple):
    """Von Mises parameters for twice the major-axis tilt minus pi, in radians."""
    concentration: float
    phase: float

    @classmethod
    def from_mean_angle(cls, *, mean_angle, concentration):
        """Specify the physical mean tilt in radians instead of doubled phase.

        Parameters
        ----------
        mean_angle : float
            Physical in-plane mean tilt between zero and pi radians.
        concentration : float
            Von Mises concentration of the doubled angle.

        Returns
        -------
        AxialTilt
            Concentration and transformed doubled-angle phase.
        """
        if not np.isfinite(mean_angle) or not 0 <= mean_angle <= np.pi:
            raise ValueError('mean_angle must be in [0, pi]')
        return cls(concentration, 2*mean_angle-np.pi)

    @property
    def mean_angle(self):
        """Preferred physical xy angle in [0, pi), undefined for a uniform law.

        Returns
        -------
        float
            Preferred axial angle in radians or NaN at zero concentration.
        """
        return (self.phase+np.pi)/2 % np.pi if self.concentration else np.nan


def _numbers(name, value, count):
    """Validate the number and finiteness of parameter values.

    Parameters
    ----------
    name : str
        Parameter name to identify in validation errors.
    value : array_like
        Candidate numeric sequence.
    count : int
        Expected number of entries.

    Returns
    -------
    tuple
        Finite floating-point entries.
    """
    try:
        x = np.asarray(value, float)
    except (ValueError, TypeError):
        x = np.array([])
    if x.shape != (count,) or not np.isfinite(x).all():
        raise ValueError(f'{name} requires {count} finite numbers')
    return tuple(map(float, x))


def _law(name, value):
    """Check lognormal spread and scale.

    Parameters
    ----------
    name : str
        Parameter name to identify in validation errors.
    value : array_like
        Log standard deviation, location and scale of the lognormal law.

    Returns
    -------
    LogNormal
        Validated shifted lognormal parameters.
    """
    law = LogNormal(*_numbers(name, value, 3))
    if law.log_std < 0 or law.scale <= 0:
        raise ValueError(f'{name} requires log_std >= 0 and scale > 0')
    return law


def _bounds(name, value, minimum):
    """Check physical cutoffs and warn about narrow intervals.

    Parameters
    ----------
    name : str
        Parameter name to identify in validation errors.
    value : tuple
        Lower and upper limits of the physical descriptor.
    minimum : float
        Smallest physically meaningful lower bound.

    Returns
    -------
    tuple
        Finite ordered limits.
    """
    lo, hi = _numbers(name, value, 2)
    if lo < minimum or hi <= lo:
        raise ValueError(f'{name} requires {minimum:g} <= lower < upper')
    if np.isclose(lo, hi, rtol=1e-12, atol=0):
        raise ValueError(f'{name} is too narrow to resolve')
    if lo/hi > .75:
        warnings.warn(f'{name} is narrow (lower/upper > 0.75). '
                      'Check that this restriction is intentional.', UserWarning, stacklevel=3)
    return lo, hi


def _check_support(name, law, bounds):
    """Check that the truncated law retains probability mass.

    Parameters
    ----------
    name : str
        Parameter name to identify in validation errors.
    law : array_like
        Log standard deviation, location and scale of the lognormal law.
    bounds : tuple
        Lower and upper limits of the physical descriptor.

    Returns
    -------
    None
        Successful validation leaves the inputs unchanged.
    """
    try:
        a, b = _interval(law, bounds)
    except ValueError as exc:
        raise ValueError(f'{name} bounds: {exc}') from exc
    if _mass(a, b) < 1e-4:
        warnings.warn(f'{name} bounds retain less than 0.01% of the distribution',
                      UserWarning, stacklevel=3)


@dataclass(frozen=True, kw_only=True)
class MicrostructureParameters:
    """Inputs for a native 3D target, a planar fit or paired 3D axis lengths.

    For dimension 2 the input laws describe profiles. Bounds always apply to
    the inferred 3D diameter and aspect. depth_power ranges from prolate (0)
    to oblate (1). For explicit 3D data provide all three full principal
    axis lengths, one scalar or an equally long vector per axis, in µm.
    Use to_target() to obtain an independent JSON-compatible target.
    """
    dimension: int = 3
    equivalent_diameter: LogNormal | None = None
    aspect_ratio: LogNormal | None = None
    tilt_angle: AxialTilt | None = None
    diameter_bounds: tuple | None = None
    aspect_bounds: tuple | None = None
    depth_power: float = 0.
    major_axis: tuple | None = None
    intermediate_axis: tuple | None = None
    minor_axis: tuple | None = None
    _target: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        """Validate the chosen input representation and construct the 3D target.

        Returns
        -------
        None
            Normalizes the supplied parameters and caches the derived target in ``_target``.
        """
        if self.dimension not in (2, 3):
            raise ValueError('dimension must be 2 or 3')
        axes = ('major_axis', 'intermediate_axis', 'minor_axis')
        explicit = any(getattr(self, name) is not None for name in axes)
        required = axes if explicit else ('equivalent_diameter', 'aspect_ratio',
                                          'diameter_bounds', 'aspect_bounds')
        missing = [key for key in (*required, 'tilt_angle') if getattr(self, key) is None]
        if missing:
            raise ValueError('Missing parameters: '+', '.join(missing))
        tilt = AxialTilt(*_numbers('tilt_angle', self.tilt_angle, 2))
        if tilt.concentration < 0 or abs(tilt.phase) > np.pi:
            raise ValueError('tilt_angle requires concentration >= 0 and phase in [-pi, pi]')
        object.__setattr__(self, 'tilt_angle', tilt)
        if not isinstance(self.depth_power, (int, float, np.number)) or not 0 <= self.depth_power <= 1:
            raise ValueError('depth_power must be in [0, 1]')
        if self.dimension == 3 and self.depth_power:
            raise ValueError('depth_power is only used for 2D inference')
        if explicit:
            target = self._axes_target(axes)
        else:
            for name in ('equivalent_diameter', 'aspect_ratio'):
                law = _law(name, getattr(self, name))
                if self.dimension == 2 and law.location != 0:
                    raise ValueError(f'2D {name} requires zero location')
                object.__setattr__(self, name, law)
            for name, minimum in [('diameter_bounds', 0.), ('aspect_bounds', 1.)]:
                object.__setattr__(self, name, _bounds(name, getattr(self, name), minimum))
            args = (self.equivalent_diameter, self.aspect_ratio, tilt,
                    self.diameter_bounds, self.aspect_bounds)
            if self.dimension == 2:
                target = ebsd_target(*args, depth_power=float(self.depth_power))
                if target['provenance']['variance_clipped']:
                    warnings.warn('Inferred 3D log diameter variance clipped to zero',
                                  UserWarning, stacklevel=2)
            else:
                target = native_target(*args)
            _check_support('equivalent_diameter', target['gs_param'], self.diameter_bounds)
            _check_support('aspect_ratio', target['ar_param'], self.aspect_bounds)
        object.__setattr__(self, '_target', target)

    def _axes_target(self, axes):
        """Validate ordered principal lengths and derive diameter and aspect summaries.

        Parameters
        ----------
        axes : tuple
            Attribute names for major, intermediate and minor axis samples.

        Returns
        -------
        dict
            Empirical target containing the paired full lengths.

        Notes
        -----
        Stores the validated axis samples on the parameter object.
        """
        if self.dimension != 3 or any(v is not None for v in (
                self.equivalent_diameter, self.aspect_ratio, self.diameter_bounds, self.aspect_bounds)):
            raise ValueError('Explicit 3D axes replace diameter and aspect laws and bounds')
        columns = [np.atleast_1d(np.asarray(getattr(self, key), float)) for key in axes]
        if any(col.ndim != 1 or not col.size or col.shape != columns[0].shape for col in columns):
            raise ValueError('All three axes require equally long, nonempty vectors')
        samples = np.column_stack(columns)
        if (not np.isfinite(samples).all() or (samples <= 0).any()
                or (np.diff(samples, axis=1) > 0).any()):
            raise ValueError('Expected finite major_axis >= intermediate_axis >= minor_axis > 0')
        for key, col in zip(axes, columns):
            object.__setattr__(self, key, tuple(map(float, col)))
        with np.errstate(over='ignore', under='ignore'):
            volumes = samples.prod(axis=1)
        if not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError('Axis lengths give volumes outside numerical range')
        diameter = np.cbrt(volumes)
        aspect = samples[:, 0]/samples[:, 2]
        # Retain log-moment summaries for consumers of the original schema.
        # Generation and comparisons use the actual empirical population.
        for key, values in [('equivalent_diameter', diameter), ('aspect_ratio', aspect)]:
            logs = np.log(values)
            object.__setattr__(self, key, LogNormal(float(logs.std()), 0., float(np.exp(logs.mean()))))
        target = native_target(self.equivalent_diameter, self.aspect_ratio, self.tilt_angle)
        target['axis_lengths'] = samples.tolist()
        target['provenance'].update(model='empirical-3d-axes', axes='major, intermediate, minor (full lengths)')
        return target

    @classmethod
    def from_report(cls, report, *, diameter_bounds=None, aspect_bounds=None,
                    depth_power=0., phase_id=None):
        """Fit selected EBSD profiles using the same estimator as infer_3d.

        Parameters
        ----------
        report : Report
            Planar measurements with profile selection and map calibration.
        diameter_bounds : tuple, optional
            Lower and upper 3D equivalent diameters in micrometres.
        aspect_bounds : tuple, optional
            Lower and upper bounds on the 3D major/minor ratio.
        depth_power : float, optional
            Exponent of the aspect ratio for the out-of-plane axis, from zero to one.
        phase_id : int, optional
            Restrict measurements to this phase ID, or use all phases when omitted.

        Returns
        -------
        MicrostructureParameters
            Profile fits and inferred target with measurement provenance.
        """
        from .comparison import _fit_profiles
        diameter, aspect, tilt, metadata = _fit_profiles(report, phase_id)
        result = cls(dimension=2, equivalent_diameter=diameter, aspect_ratio=aspect,
                     tilt_angle=tilt, diameter_bounds=diameter_bounds,
                     aspect_bounds=aspect_bounds, depth_power=depth_power)
        result._target['provenance'].update(metadata)
        return result

    @classmethod
    def from_axis_distributions(cls, *, major_axis, intermediate_axis, minor_axis,
                                axis_bounds, tilt_angle, samples=1024):
        """Pair equal quantiles of three bounded lognormal full-length laws.

        axis_bounds is one lower/upper pair per axis, in descending axis order.
        This assumes perfect rank correlation. Supply paired observations to
        the constructor directly when the joint distribution is known.

        Parameters
        ----------
        major_axis : array_like
            Log standard deviation, location and scale of the lognormal law.
        intermediate_axis : array_like
            Log standard deviation, location and scale of the lognormal law.
        minor_axis : array_like
            Log standard deviation, location and scale of the lognormal law.
        axis_bounds : array_like
            Three lower and upper limits in µm in descending axis order.
        tilt_angle : array_like
            Von Mises concentration and phase for twice the axial tilt minus pi.
        samples : int, optional
            Number of paired probability midpoints.

        Returns
        -------
        MicrostructureParameters
            Empirical axis population sampled at matching ranks.
        """
        if not isinstance(samples, (int, np.integer)) or samples < 2:
            raise ValueError('samples must be an integer >= 2')
        if np.shape(axis_bounds) != (3, 2):
            raise ValueError('axis_bounds requires three lower/upper pairs')
        p = (np.arange(samples)+.5)/samples
        axes = {}
        for (name, value), limits in zip(
                [('major_axis', major_axis), ('intermediate_axis', intermediate_axis),
                 ('minor_axis', minor_axis)], axis_bounds):
            law = _law(name, value)
            bounds = _bounds(name+'_bounds', limits, 0.)
            _check_support(name, law, bounds)
            axes[name] = _lognormal_quantile(law, bounds, p)
        result = cls(**axes, tilt_angle=tilt_angle)
        result._target['provenance'].update(axis_sampling='paired midpoint quantiles')
        return result

    @property
    def equivalent_diameter_3d(self):
        """Native or inferred 3D law, or log-moment summary for explicit axes.

        Returns
        -------
        LogNormal
            Equivalent diameter law in micrometres.
        """
        return LogNormal(*self._target['gs_param'])

    @property
    def aspect_ratio_3d(self):
        """Native or inferred major/minor law, or summary for explicit axes.

        Returns
        -------
        LogNormal
            Dimensionless major/minor ratio law.
        """
        return LogNormal(*self._target['ar_param'])

    def to_target(self):
        """Return the validated native or inferred 3D target.

        Returns
        -------
        dict
            Deep copy of the validated target and its provenance.
        """
        return deepcopy(self._target)
