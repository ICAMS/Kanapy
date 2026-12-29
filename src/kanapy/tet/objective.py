"""Objective and moment derivatives specific to fixed-topology GB morphing."""
import numpy as np
from scipy.special import i0e, i1e

from ..analysis.grain_statistics import quantiles


def _match(values, target):
    """Average subgradients at tied ranks to preserve permutation symmetry.

    Parameters
    ----------
    values : array_like
        Measured positive descriptors.
    target : array_like
        Target quantiles in ascending order.

    Returns
    -------
    tuple
        Half mean squared log mismatch, derivatives in log space and sorted indices.
    """
    order = np.argsort(values, kind='stable')
    residual = np.log(values[order])-np.log(target)
    starts = np.r_[0, np.flatnonzero(np.diff(values[order]))+1]
    counts = np.diff(np.r_[starts, len(values)])
    derivative = np.empty_like(values)
    derivative[order] = np.repeat(np.add.reduceat(residual, starts)/counts, counts)/len(values)
    return float(.5*np.mean(residual**2)), derivative, order.tolist()


def _ramp(x, threshold):
    """Turn axis resolution into a smooth confidence weight.

    Parameters
    ----------
    x : array_like
        Nonnegative measures of axis resolution.
    threshold : float
        Value at which the weight reaches unity.

    Returns
    -------
    tuple
        Smooth weights and first derivatives.
    """
    t = np.minimum(x/threshold, 1.)
    return t*t*(3-2*t), 6*t*(1-t)/threshold


def _tilt(lam, axes, om_param, tilt_weight, plane_weight):
    """Suppress unstable axes and charge the maximal moment loss per missing axis.

    Parameters
    ----------
    lam : ndarray
        Ascending eigenvalues of each grain covariance.
    axes : ndarray
        Corresponding eigenvectors in columns.
    om_param : array_like
        Von Mises concentration and phase for twice the axial tilt minus pi.
    tilt_weight : float
        Weight for the axial moment mismatch.
    plane_weight : float
        Weight for out-of-plane deviations.

    Returns
    -------
    tuple
        Tilt and plane losses, covariance gradient, axis weights and moment residual.
    """
    n = len(lam)
    major = axes[:, :, 2]
    x, y = major[:, :2].T
    q = x*x+y*y
    gap = 1-lam[:, 1]/lam[:, 2]
    a, da = _ramp(gap, 1.e-3)
    b, db = _ramp(q, 1.e-4)
    w = a*b
    phi = 2*np.arctan2(y, x)-np.pi
    axial = np.column_stack((np.cos(phi), np.sin(phi)))
    k, phase = om_param
    target = i1e(k)/i0e(k)*np.array([np.cos(phase), np.sin(phase)])
    delta = (w @ axial)/n-target
    # |delta| <= 2. Hence decreasing a weight at fixed direction cannot improve fit.
    loss = .5*(delta @ delta)+2*np.mean(1-w)
    # For resolved axes this is half the mean squared z component.
    # Charge the maximum penalty at a repeated major eigenvalue, where
    # the eigensolver's arbitrary choice of direction must have no effect.
    plane = .5*np.mean(1-a*q)
    scale = tilt_weight if plane_weight else 1.
    dw = scale*(axial @ delta-2)/n
    dphi = scale*w*(axial[:, 0]*delta[1]-axial[:, 1]*delta[0])/n
    dv = np.zeros_like(major)
    dv[:, :2] = 2*(np.divide(dphi, q, out=np.zeros(n), where=q > 0)[:, None]
                    * np.column_stack((-y, x)) + (dw*a*db)[:, None]*major[:, :2])
    dv[:, :2] -= (plane_weight/n*a)[:, None]*major[:, :2]
    lower = axes[:, :, :2]
    denom = lam[:, 2:]-lam[:, :2]
    coeff = np.divide(np.einsum('nij,ni->nj', lower, dv), denom,
                      out=np.zeros_like(denom), where=denom > 0)
    gradient = np.einsum('nij,nj,nk->nik', lower, coeff, major)
    dg = (dw*b-.5*plane_weight*q/n)*da/lam[:, 2]
    gradient += np.einsum('ni,nj,n->nij', major, major, dg*(1-gap))
    gradient -= np.einsum('ni,nj,n->nij', axes[:, :, 1], axes[:, :, 1], dg)
    gradient = .5*(gradient+gradient.transpose(0, 2, 1))
    if not plane_weight:
        gradient *= tilt_weight
    return float(loss), float(plane), gradient, w, delta


def loss_gradient(volumes, covariances, target, weights=(1., 1., 1.), *,
                  prolate_weight=0., minor_axis_weight=.5, out_of_plane_weight=.5):
    """Return loss, dE/dV, symmetric dE/dC and unweighted diagnostics.

    For a >= b >= c, match a/c by default. At prolate_weight=1 match a/b,
    penalize log(b/c) and keep the major axis near the xy plane. Both
    additional terms are scaled by the aspect and prolate weights. Intermediate
    values interpolate the two losses, each with its own rank ordering.
    Stable rank lists index the supplied arrays. Compare lists across calls
    to detect rank changes. Repeated eigenvalues use averaged projectors.

    Parameters
    ----------
    volumes : array_like
        Positive grain volumes.
    covariances : ndarray
        Spatial covariance matrices with shape (n, 3, 3).
    target : dict
        Number-weighted three-dimensional target laws and provenance.
    weights : array_like, optional
        Weights for diameter, aspect ratio and tilt losses, in that order.
    prolate_weight : float, optional
        Fraction of the aspect objective assigned to the prolate model.
    minor_axis_weight : float, optional
        Relative penalty for unequal transverse axes.
    out_of_plane_weight : float, optional
        Relative penalty for major axes tilted out of the xy plane.

    Returns
    -------
    tuple
        Energy, volume derivatives, covariance derivatives and diagnostic values.
    """
    v, c, weights = [np.asarray(arg, float) for arg in (volumes, covariances, weights)]
    if (v.ndim != 1 or not v.size or c.shape != (v.size, 3, 3) or weights.shape != (3,)
            or np.any(weights < 0) or np.any(v <= 0)
            or not all(np.isfinite(arg).all() for arg in (v, c, weights))
            or not np.allclose(c, c.transpose(0, 2, 1))):
        raise ValueError('Expected positive volumes, symmetric covariance and nonnegative weights')
    if (not 0 <= prolate_weight <= 1 or
            not np.isfinite([minor_axis_weight, out_of_plane_weight]).all() or
            min(minor_axis_weight, out_of_plane_weight) < 0):
        raise ValueError('Expected prolate_weight in [0, 1] and finite nonnegative shape weights')
    lam, axes = np.linalg.eigh(.5*(c+c.transpose(0, 2, 1)))
    if np.any(lam <= 0):
        raise ValueError('Grain covariance must be positive definite')
    d, r = quantiles(target, v.size)
    size, ds, size_order = _match(np.cbrt(6*v/np.pi), d)
    aspect, dr, aspect_order = _match(np.sqrt(lam[:, 2]/lam[:, 0]), r)
    wp = weights[1]*prolate_weight
    tilt, plane, dc, w, delta = _tilt(lam, axes, target['om_param'], weights[2],
                                      wp*out_of_plane_weight)
    # Derivatives with respect to the three log axis lengths, ascending.
    derivatives = np.zeros_like(lam)
    derivatives[:, 2] = (1-prolate_weight)*dr
    derivatives[:, 0] = -derivatives[:, 2]
    energy = float(weights @ [size, (1-prolate_weight)*aspect, tilt])
    if prolate_weight:
        elongation, de, _ = _match(np.sqrt(lam[:, 2]/lam[:, 1]), r)
        log_bc = .5*np.log(lam[:, 1]/lam[:, 0])
        minor = .5*np.mean(log_bc**2)
        derivatives[:, 2] += prolate_weight*de
        derivatives[:, 1] = prolate_weight*(minor_axis_weight*log_bc/v.size-de)
        derivatives[:, 0] -= prolate_weight*minor_axis_weight*log_bc/v.size
        energy += wp*(elongation + minor_axis_weight*minor + out_of_plane_weight*plane)
    dvolume = weights[0]*ds
    if 'axis_lengths' in target:
        # Match the marginals of the volume-equivalent principal lengths.
        # log L_i = log D + log sqrt(lambda_i) - mean(log sqrt(lambda)).
        samples = np.asarray(target['axis_lengths'], float)[:, ::-1]
        p = (np.arange(v.size)+.5)/v.size
        desired = np.quantile(samples, p, axis=0, method='inverted_cdf')
        lengths = np.sqrt(lam)
        lengths *= (6*v/(np.pi*lengths.prod(axis=1)))[:, None]**(1/3)
        axis_gradient = np.empty_like(lam)
        axis_loss = 0.
        for j in range(3):
            loss, axis_gradient[:, j], _ = _match(lengths[:, j], desired[:, j])
            axis_loss += loss/3
        energy += weights[1]*axis_loss
        dvolume += weights[1]*axis_gradient.mean(axis=1)
        derivatives += (axis_gradient-axis_gradient.mean(axis=1, keepdims=True))/3
    for j in range(3):
        mask = np.isclose(lam, lam[:, j, None], rtol=1.e-12, atol=0)
        factor = .5*weights[1]*derivatives[:, j]/(lam[:, j]*mask.sum(axis=1))
        dc += np.einsum('nij,nkj,nj->nik', axes, axes, mask*factor[:, None])
    info = dict(size=size, aspect=aspect, tilt=tilt, size_order=size_order,
                aspect_order=aspect_order, valid_axes=int((w == 1).sum()),
                axis_weights=w.tolist(), effective_axes=float(w.sum()),
                moment_error=float(np.linalg.norm(delta)))
    if prolate_weight:
        info.update(elongation=elongation, minor_axis=float(minor), out_of_plane=plane)
    if 'axis_lengths' in target:
        info['axis_lengths'] = axis_loss
    return float(energy), dvolume/(3*v), dc, info
