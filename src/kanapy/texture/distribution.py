"""Weighted phase textures and reduction to realised RVE grains."""
from dataclasses import dataclass

import numpy as np
from scipy.special import betaln

from .._contracts import GrainTable, OrientationAssignment, OrientationField
from .._crystal import get_backend, left_multiply


def _kernel_power(halfwidth_deg):
    """Convert angular half-width to the de la Vallée Poussin exponent.

    Parameters
    ----------
    halfwidth_deg : float
        Half-width in degrees.

    Returns
    -------
    float
        Exponent k with cos(halfwidth/2)**(2*k) equal to one half.
    """
    angle = np.deg2rad(halfwidth_deg)/2
    if halfwidth_deg > 90:
        return np.log(.5)/(2*np.log(np.cos(angle)))
    return np.log(.5)/np.log1p(-np.sin(angle)**2)


@dataclass(frozen=True)
class PhaseODF:
    """Discrete weighted support with a symmetry-averaged cosine-power kernel."""
    quaternions: np.ndarray
    weights: np.ndarray
    symmetry: str
    halfwidth_deg: float
    operators: np.ndarray

    def evaluate(self, quaternions):
        """Density relative to normalized Haar measure (random density equals one).

        For a uniform unit quaternion the squared scalar part has law
        Beta(1/2, 3/2). Its k-th moment normalizes the angular kernel
        cos(theta/2)**(2*k). Opposite quaternion signs are equivalent.

        Parameters
        ----------
        quaternions : array_like
            Scalar-first unit quaternions with final dimension four.

        Returns
        -------
        ndarray
            Orientation density with the leading dimensions of the query array.
        """
        query = np.asarray(quaternions, float)
        if query.shape[-1:] != (4,) or not np.allclose(
                np.linalg.norm(query, axis=-1), 1., atol=1e-7, rtol=0):
            raise ValueError('Expected unit query quaternions')
        query = query.reshape(-1, 4)
        result = np.zeros(len(query))
        for start in range(0, len(query), 32):
            batch = query[start:start+32]
            for j in range(0, len(self.weights), 2048):
                kernel = self._kernel(batch, self.quaternions[j:j+2048])
                result[start:start+len(batch)] += kernel @ self.weights[j:j+2048]
        return result.reshape(np.shape(quaternions)[:-1])

    def _kernel(self, query, support):
        """Evaluate the angular kernel against all symmetry equivalents.

        Parameters
        ----------
        query : ndarray
            Scalar-first query quaternions.
        support : ndarray
            Kernel centre quaternions.

        Returns
        -------
        ndarray
            Symmetry-averaged kernel value for each query and support pair.
        """
        k = _kernel_power(self.halfwidth_deg)
        scale = np.exp(betaln(.5, 1.5)-betaln(k+.5, 1.5))
        images = np.vstack([left_multiply(query, op) for op in self.operators])
        dot = images @ support.T
        kernels = np.minimum(1., dot*dot)**k
        return scale * kernels.reshape(len(self.operators), len(query), len(support)).mean(axis=0)


@dataclass(frozen=True)
class ReducedTexture:
    """One volume-aware support point per grain and probe errors per phase."""
    assignment: OrientationAssignment
    volumes: np.ndarray
    weighting: str
    probe_error: dict


def fit(orientations: OrientationField, *, weighting='pixel_area', grain_ids=None,
        halfwidth_deg=10., backend='orix'):
    """Fit one ODF per indexed phase of a uniform pixel grid.

    For weighting='grain', give each grain equal total weight divided
    over its measured pixels. Zero and masked IDs are excluded in this mode.

    Parameters
    ----------
    orientations : OrientationField
        Valid measured rotations with per-phase crystal symmetry.
    weighting : str, optional
        Weight by pixel_area or grain.
    grain_ids : array_like, optional
        Grain ID of each measurement for grain weighting.
    halfwidth_deg : float, optional
        Kernel half-width in degrees.
    backend : str or CrystalBackend, optional
        Crystallographic service instance or the orix backend name.

    Returns
    -------
    dict
        Phase IDs mapped to fitted orientation distributions.
    """
    if not np.isfinite(halfwidth_deg) or not .001 <= halfwidth_deg < 180.:
        raise ValueError('Expected a halfwidth in degrees between 0.001 and 180')
    if weighting not in ('pixel_area', 'grain'):
        raise ValueError("Expected weighting='pixel_area' or 'grain'")
    service = get_backend(backend)
    valid = orientations.valid.copy()
    if weighting == 'grain':
        labels = np.asarray(grain_ids)
        if labels.shape != valid.shape or labels.dtype.kind not in 'iu' or np.any(labels < 0):
            raise ValueError('Grain weighting requires aligned grain_ids')
        valid &= labels > 0
    if not valid.any():
        raise ValueError('No valid orientations')
    result = {}
    for phase in np.unique(orientations.phase_ids[valid]):
        mask = valid & (orientations.phase_ids == phase)
        q = orientations.quaternions[mask]
        weights = np.ones(len(q))
        if weighting == 'grain':
            _, rows, counts = np.unique(labels[mask], return_inverse=True, return_counts=True)
            weights /= counts[rows]
        symmetry = orientations.symmetries[phase]
        result[int(phase)] = PhaseODF(q, weights/weights.sum(), symmetry,
                                      halfwidth_deg, service.operators(symmetry))
    return result


def _probe_error(reference, fitted, weights, rows):
    """Relative L2 difference at sampled probes, not a global ODF distance.

    Parameters
    ----------
    reference : array_like
        Reference density at probe orientations.
    fitted : ndarray
        Kernel responses on the same probes.
    weights : array_like
        Weights assigned to the reduced support.
    rows : array_like
        Selected support indices.

    Returns
    -------
    float
        Relative Euclidean norm of the density discrepancy.
    """
    prediction = fitted[rows].T @ weights
    return float(np.linalg.norm(prediction-reference) / np.linalg.norm(reference))


def reduce(odf, *, grains: GrainTable, weighting='volume', seed=0, backend='orix'):
    """Stratify each phase's empirical CDF using actual grain mass intervals.

    Select among eight seeded candidate draws using density error at up to
    sixteen reference orientations. This diagnostic is local to these probes.

    Parameters
    ----------
    odf : dict
        Fitted phase orientation distributions.
    grains : GrainTable
        Grain identities, phases and volumes for the RVE.
    weighting : str, optional
        Weight by grain volume or equally by grain.
    seed : int, optional
        Seed controlling the random sequence.
    backend : str or CrystalBackend, optional
        Crystallographic service instance or the orix backend name.

    Returns
    -------
    ReducedTexture
        Phase-matched orientation support, grain weights and error measures.
    """
    if weighting not in ('volume', 'grain'):
        raise ValueError("Expected weighting='volume' or 'grain'")
    rng = np.random.default_rng(seed)
    service = get_backend(backend)
    euler = np.empty((len(grains.ids), 3))
    errors = {}
    for phase in np.unique(grains.phase_ids):
        if phase not in odf:
            raise ValueError(f'No fitted texture for phase {phase}')
        model = odf[phase]
        ids = np.flatnonzero(grains.phase_ids == phase)
        ids = ids[np.argsort(grains.ids[ids])]
        mass = grains.volumes[ids] if weighting == 'volume' else np.ones(len(ids))
        mass = mass/mass.sum()
        cdf = np.cumsum(model.weights)
        cdf[-1] = 1.
        proposals = []
        for _ in range(8):
            order = rng.permutation(len(ids))
            u = np.cumsum(mass[order]) - mass[order]*rng.random(len(ids))
            chosen = np.empty(len(ids), int)
            chosen[order] = np.searchsorted(cdf, np.clip(u, 0., 1.))
            proposals.append(chosen)
        q = model.quaternions
        probes = q[rng.choice(len(q), size=min(16, len(q)), p=model.weights)]
        reference = model.evaluate(probes)
        # Reuse the symmetric kernel matrix across trials, including repeats.
        samples, inverse = np.unique(np.array(proposals).ravel(), return_inverse=True)
        fitted = model._kernel(probes, q[samples]).T
        scores = [_probe_error(reference, fitted, mass, rows)
                  for rows in inverse.reshape(len(proposals), -1)]
        winner = int(np.argmin(scores))
        euler[ids] = service.to_euler(q[proposals[winner]])
        errors[int(phase)] = scores[winner]
    assignment = OrientationAssignment(grains.ids, grains.phase_ids, euler)
    return ReducedTexture(assignment, grains.volumes.copy(), weighting, errors)


def assign(reduced: ReducedTexture, *, grains: GrainTable, seed=0):
    """Randomize only equal-mass, same-phase slots to preserve the achieved fit.

    Parameters
    ----------
    reduced : ReducedTexture
        Reduced orientations and their phase membership.
    grains : GrainTable
        Grain identities, phases and volumes for the RVE.
    seed : int, optional
        Seed controlling the random sequence.

    Returns
    -------
    OrientationAssignment
        Euler triplets aligned to the destination grain and phase IDs.
    """
    source = reduced.assignment
    angles = source.aligned(grains)
    groups = {}
    if reduced.weighting == 'volume':
        order = np.argsort(grains.ids)
        if not np.array_equal(reduced.volumes[np.argsort(source.ids)], grains.volumes[order]):
            raise ValueError('Grain volumes changed since texture reduction')
    for i in np.argsort(grains.ids):
        key = (grains.phase_ids[i], grains.volumes[i] if reduced.weighting == 'volume' else 1)
        groups.setdefault(key, []).append(i)
    rng = np.random.default_rng(seed)
    for indices in groups.values():
        angles[indices] = angles[rng.permutation(indices)]
    return OrientationAssignment(grains.ids, grains.phase_ids, angles, source.unit)


def ipf_colors(assignment, *, symmetries, direction=(0., 0., 1.), backend='orix'):
    """RGB per assignment row for a common specimen direction and phase groups.

    Parameters
    ----------
    assignment : OrientationAssignment
        Grain rotations and phase identifiers.
    symmetries : dict
        Point group name for each phase.
    direction : array_like, optional
        Nonzero specimen direction for inverse pole figure colouring.
    backend : str or CrystalBackend, optional
        Crystallographic service instance or the orix backend name.

    Returns
    -------
    ndarray
        RGB triplets in assignment order.
    """
    service = get_backend(backend)
    colors = np.empty_like(assignment.euler)
    for phase in np.unique(assignment.phase_ids):
        if phase not in symmetries:
            raise ValueError(f'Missing symmetry for phase {phase}')
        mask = assignment.phase_ids == phase
        q = service.from_euler(assignment.euler[mask], unit=assignment.unit)
        colors[mask] = service.ipf_colors(q, symmetries[phase], direction)
    return colors
