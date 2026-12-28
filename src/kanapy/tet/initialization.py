"""Estimate a BCC pitch and a common Voronoi metric from an axial shape law."""
from itertools import permutations

import numpy as np
from scipy.special import i0e, i1e

from ..analysis.grain_statistics import inverse_cdf


def lattice_bias(target, strength):
    """Mean log stretch of axes r:1:r**b, rotated by the axial von Mises law."""
    if target is None:
        raise ValueError('Anisotropic initialization requires a 3D target')
    ratio = float(inverse_cdf(target, .5)[1])
    kappa, phase = target['om_param']
    # The fitted angular variable is 2*theta-pi, not theta.
    resultant = i1e(kappa)/i0e(kappa)
    cosine, sine = -resultant*np.array([np.cos(phase), np.sin(phase)])
    depth = target['provenance'].get('depth_power', 0.)
    stretch = strength*min(np.log(ratio), np.log(3.))
    diagonal = stretch*np.array([.5*(1+cosine), .5*(1-cosine), depth])
    # Off-axis component in pitch-normalized coordinates. Bound obliquity
    # to avoid flattening the reference cells under very concentrated laws.
    shear = np.clip(-stretch*sine, -.35, .35)
    return diagonal-diagonal.mean(), shear


def select_lattice(candidates, bias, n, tolerance, boundary_inset):
    """Compare axis permutations by log-pitch error, respecting the count window."""
    eligible = [c for c in candidates if c[0] <= n*tolerance]
    if not eligible:
        nearest = min(c[0] for c in candidates)
        eligible = [c for c in candidates if c[0] == nearest]
    # Complete pairs of sublattices avoid the extra corner layer which
    # can produce nearly coincident junctions after clipping.
    eligible = [c for c in eligible if not c[3]] or eligible
    choices = []
    for error, _, dims, corner in eligible:
        for shape in sorted(set(permutations(dims))):
            pitch = -np.log(np.array(shape) - (0. if corner else .5) + 2*boundary_inset)
            mismatch = np.sum((pitch-pitch.mean()-bias)**2)
            choices.append((mismatch, error, shape, corner))
    return min(choices)[2:]


def pitch_metric(inverse_pitch, bias, shear):
    """Normalize cell pitches, then correct 10% of the residual log stretch.

    Cap the correction at 0.04 per axis to limit distortion on coarse
    integer grids. The bounded xy coupling keeps the metric positive definite.
    """
    log_scale = np.log(inverse_pitch)
    mismatch = bias + log_scale - log_scale.mean()
    scales = inverse_pitch*np.exp(-np.clip(.1*mismatch, -.04, .04))
    metric = np.diag(scales**2)
    metric[0, 1] = metric[1, 0] = shear*scales[0]*scales[1]
    return metric


def perturb_centers(seeds, pitch, wave, noise, seed):
    """One transverse sinusoid per axis and independent uniform center jitter."""
    if noise and seed is None:
        raise ValueError('center_jitter requires a seed')
    # Evaluate all components on the same undisturbed sites. Each shear
    # repeats after one box length in the next coordinate.
    delta = wave*np.sin(2*np.pi*seeds[:, [1, 2, 0]])
    if noise:
        rng = np.random.default_rng(seed)
        delta += noise*rng.uniform(-1., 1., seeds.shape)
    return seeds + pitch*delta
