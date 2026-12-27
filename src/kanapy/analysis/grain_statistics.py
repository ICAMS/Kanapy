"""Number-weighted targets for statistical RVE generation.

Lengths use micrometres. The xy plane corresponds to EBSD row and column
coordinates, with the axial variable phi = 2 atan2(y, x) - pi in radians.
All populations are number weighted. No per-grain targets are stored.
"""
from math import comb

import numpy as np
from scipy.special import ndtr, ndtri


def _params(values, length):
    data = np.asarray(values, float)
    if data.shape != (length,) or not np.isfinite(data).all() or data[0] < 0:
        raise ValueError('Invalid distribution parameters')
    if length == 3 and data[2] <= 0:
        raise ValueError('Lognormal scale must be positive')
    return data.tolist()


def _bounds(bounds, minimum):
    lo, hi = bounds
    lo = float(lo)
    hi = np.inf if hi is None else float(hi)
    if not np.isfinite(lo) or lo < 0 or not hi > max(lo, minimum):
        raise ValueError('Invalid truncation interval')
    return [max(lo, minimum), None if np.isposinf(hi) else hi]


def _interval(params, bounds):
    sigma, loc, scale = params
    lo, hi = bounds
    hi = np.inf if hi is None else hi
    if sigma == 0:
        if not (lo <= loc+scale <= hi and loc+scale > 0):
            raise ValueError('Point mass outside physical support')
        return -np.inf, np.inf
    if hi <= loc:
        raise ValueError('No probability in target interval')
    a = -np.inf if lo <= loc else np.log((lo-loc)/scale)/sigma
    b = np.log((hi-loc)/scale)/sigma
    if _mass(a, b) <= 0:
        raise ValueError('No resolvable probability in target interval')
    return a, b


def _mass(a, b):
    return ndtr(-a)-ndtr(-b) if a > 0 else ndtr(b)-ndtr(a)


def native_target(gs_param, ar_param, om_param, diameter_bounds=(0, None),
                  aspect_bounds=(1, None)):
    """Freeze a JSON-compatible 3D law from [sigma, loc, scale] and [kappa, phase].

    The two lognormals are conditioned on the requested physical supports.
    Aspect ratios below unity are excluded, including for a lower cutoff of 0.95.
    """
    target = dict(version=1, gs_param=_params(gs_param, 3), ar_param=_params(ar_param, 3),
                  om_param=_params(om_param, 2), diameter_bounds=_bounds(diameter_bounds, 0.),
                  aspect_bounds=_bounds(aspect_bounds, 1.),
                  provenance=dict(model='native-3d', length_unit='um',
                                  angle='2*xy_tilt-pi (rad)'))
    _interval(target['gs_param'], target['diameter_bounds'])
    _interval(target['ar_param'], target['aspect_bounds'])
    return target


def ebsd_target(gs_param, ar_param, om_param, diameter_bounds=(0, None),
                aspect_bounds=(1, None), depth_power=0.):
    """Approximate untruncated parent laws before applying 3D cutoffs.

    Assume independent lognormal D, r and ellipsoid axes proportional to
    (r, 1, r**b) with the major axis in xy. A plane hits in proportion to
    D*r**(-2a), a=(1-2b)/6. Observed log diameter equals log D + a log r
    + log(1-U²)/2 for U uniform on [0,1]. Exponential tilting shifts normal
    means by variance times the exponent, preserving variances. Offset noise
    has mean log(2)-1 and variance 1-pi²/12. Treat the fitted log medians as
    log means. Truncation and EBSD segmentation introduce unmodelled bias.
    """
    sd, ld, d = _params(gs_param, 3)
    sr, lr, r = _params(ar_param, 3)
    if ld or lr or not 0 <= depth_power <= 1:
        raise ValueError('EBSD requires zero offsets and depth_power in [0,1]')
    a = (1-2*depth_power)/6
    var = sd**2-a*a*sr**2-(1-np.pi**2/12)
    d3 = np.exp(np.log(d)-a*np.log(r)-max(var, 0.)-np.log(2)+1)
    r3 = r*np.exp(2*a*sr**2)
    target = native_target([np.sqrt(max(var, 0.)), 0, d3], [sr, 0, r3],
                           om_param, diameter_bounds, aspect_bounds)
    target['provenance'].update(
        model='approximate-log-moment-inversion', depth_power=float(depth_power),
        axes='r:1:r**depth_power, major axis in xy', inclusion='normal caliper',
        offset='uniform conditional on hit', variance_clipped=bool(var < 0),
        measured_2d=dict(gs_param=_params(gs_param, 3), ar_param=_params(ar_param, 3),
                         om_param=_params(om_param, 2)))
    return target


def inverse_cdf(target, p):
    """Return diameter and aspect quantiles for interior probabilities p."""
    p = np.asarray(p, float)
    if not np.all((0 < p) & (p < 1)):
        raise ValueError('Use interior probabilities')
    def evaluate(params, bounds):
        sigma, loc, scale = params
        if sigma == 0:
            return np.full_like(p, loc+scale)
        a, b = _interval(params, bounds)
        # Work in the nearer tail to avoid rounding probabilities to one.
        z = np.where(p < .5, ndtri(ndtr(a)+p*_mass(a, b)),
                     -ndtri(ndtr(-b)+(1-p)*_mass(a, b)))
        if a >= 0:
            z = -ndtri(ndtr(-b)+(1-p)*_mass(a, b))
        elif b <= 0:
            z = ndtri(ndtr(a)+p*_mass(a, b))
        return loc+scale*np.exp(sigma*z)
    return (evaluate(target['gs_param'], target['diameter_bounds']),
            evaluate(target['ar_param'], target['aspect_bounds']))


def quantiles(target, n):
    """Equal-mass midpoint samples in physical units, without volume rescaling."""
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError('Positive integer grain count required')
    return inverse_cdf(target, (np.arange(n)+.5)/n)


def estimate_count(target, box_length):
    """Nearest positive integer using the truncated law's exact third moment."""
    if not np.isfinite(box_length) or box_length <= 0:
        raise ValueError('Box length must be finite and positive')
    s, loc, scale = target['gs_param']
    a, b = _interval(target['gs_param'], target['diameter_bounds'])
    m3 = sum(comb(3, k)*loc**(3-k)*scale**k*np.exp(.5*(k*s)**2)
             *_mass(a-k*s, b-k*s)/_mass(a, b) for k in range(4))
    if not np.isfinite(m3) or m3 <= 0:
        raise ValueError('Cannot resolve mean volume')
    return max(1, round(6*box_length**3/(np.pi*m3)))
