"""Directional ordered-pair statistics on calibrated labelled pixels."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Correlations:
    """Each key gives one probability per lag and shares the same denominator."""

    lags: np.ndarray
    displacements: np.ndarray
    support: np.ndarray
    probabilities: dict
    unit: str
    wrap: bool


def _pairs(values, lag, wrap):
    """Pair pixels separated by a given lag.

    Parameters
    ----------
    values : ndarray
        Two-dimensional field of pixel values.
    lag : array_like
        Signed row and column displacement in pixels.
    wrap : bool
        Wrap offsets across the image edges.

    Returns
    -------
    tuple
        Aligned arrays of starting and displaced pixels.
    """
    if wrap:
        return values, np.roll(values, -lag, axis=(0, 1))
    first = tuple(slice(max(0, -d), n-max(0, d)) for n, d in zip(values.shape, lag))
    second = tuple(slice(max(0, d), n-max(0, -d)) for n, d in zip(values.shape, lag))
    return values[first], values[second]


def _fft_counts(a, b, lags, wrap):
    """Integer pair sums from circular or zero-padded cross-correlation.

    Parameters
    ----------
    a : ndarray
        Indicator field at the start of each pair.
    b : ndarray
        Indicator field at the end of each pair.
    lags : array_like
        Integer row and column offsets in pixels.
    wrap : bool
        Use circular rather than zero-padded correlation.

    Returns
    -------
    ndarray
        Integer pair counts in lag order.
    """
    from scipy.fft import irfftn, next_fast_len, rfftn

    shape = a.shape if wrap else tuple(next_fast_len(2*n-1) for n in a.shape)
    cross = np.conj(rfftn(a, s=shape))*rfftn(b, s=shape)
    counts = irfftn(cross, s=shape)[tuple((lags % shape).T)]
    if not wrap:
        counts[(np.abs(lags) >= a.shape).any(axis=1)] = 0
    return np.rint(counts).astype(np.int64)


def two_point(image, lags, *, kinds=('same_grain', 'phase'), wrap=False, phases=None,
              method='direct'):
    """Count ordered pairs at integer (row, column) displacements.

    Inputs are profile labels. Use same_parent to count disjoint profiles of
    one source grain together. Finite windows only count valid overlapping
    endpoints. For periodic bulk correlations set wrap explicitly. Missing
    support gives NaN. Phase keys are ordered pairs of integer phase IDs.
    The FFT method accelerates phase indicators and pair support. Label
    equality stays direct to avoid a transform per grain.

    Parameters
    ----------
    image : LabelMap2D
        Calibrated planar labels and validity mask.
    lags : array_like
        Integer row and column offsets in pixels.
    kinds : iterable, optional
        Requested same_grain, same_parent or phase statistics.
    wrap : bool, optional
        Apply periodic wrapping to pixel pairs.
    phases : iterable, optional
        Phase IDs for ordered phase-pair probabilities.
    method : str, optional
        Counting method, direct or fft.

    Returns
    -------
    Correlations
        Physical lags, valid pair counts and probabilities by statistic.
    """
    if method not in ('direct', 'fft'):
        raise ValueError('Expected direct or fft method')
    lags = np.asarray(lags)
    if lags.ndim != 2 or lags.shape[1] != 2 or lags.dtype.kind not in 'iu':
        raise ValueError('Expected integer lags of shape (n, 2)')
    lags = lags.astype(np.int64)
    kinds = tuple(kinds)
    if set(kinds) - {'same_grain', 'same_parent', 'phase'}:
        raise ValueError('Unknown two-point statistic')
    images = {}
    if 'same_grain' in kinds:
        images['same_grain'] = image.labels
    if 'same_parent' in kinds:
        ids, idx = np.unique(image.labels, return_inverse=True)
        mapping = image.parent_ids or {}
        images['same_parent'] = np.array([mapping.get(g, g) for g in ids])[idx.ravel()].reshape(image.labels.shape)
    keys = list(images)
    if 'phase' in kinds:
        if image.phase_ids is None:
            raise ValueError('Phase correlation requires phase IDs')
        if phases is None:
            phases = np.unique(image.phase_ids[image.valid])
        keys.extend((int(a), int(b)) for a in phases for b in phases)
    support = np.zeros(len(lags), dtype=int)
    curves = {key: np.full(len(lags), np.nan) for key in keys}
    if method == 'fft':
        support = _fft_counts(image.valid, image.valid, lags, wrap)
        if 'phase' in kinds:
            for x in phases:
                a = image.valid & (image.phase_ids == x)
                for y in phases:
                    b = image.valid & (image.phase_ids == y)
                    counts = _fft_counts(a, b, lags, wrap)
                    np.divide(counts, support, out=curves[x, y], where=support > 0)

    for i, lag in enumerate(lags):
        if method == 'fft' and not images:
            break
        if not wrap and (np.abs(lag) >= image.labels.shape).any():
            continue
        a, b = _pairs(image.valid, lag, wrap)
        ok = a & b
        if method == 'direct':
            support[i] = ok.sum()
        if not support[i]:
            continue
        for key, values in images.items():
            a, b = _pairs(values, lag, wrap)
            curves[key][i] = np.count_nonzero(ok & (a == b))/support[i]
        if 'phase' in kinds and method == 'direct':
            a, b = _pairs(image.phase_ids, lag, wrap)
            for x in phases:
                mask = ok & (a == x)
                for y in phases:
                    curves[(x, y)][i] = np.count_nonzero(mask & (b == y))/support[i]
    return Correlations(lags, (lags*image.spacing) @ image.basis, support, curves,
                        image.unit, wrap)
