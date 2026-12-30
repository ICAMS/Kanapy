"""Synthetic Bunge textures on SO(3), with one orientation per physical grain."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv

from .._contracts import GrainTable, OrientationAssignment
from .._crystal import get_backend, left_multiply
from .distribution import PhaseODF, _kernel_power


@dataclass(frozen=True)
class SyntheticODF:
    """One phase's normalized mixture. Empty components denote a uniform ODF."""
    symmetry: str
    operators: np.ndarray
    components: tuple
    fractions: np.ndarray
    weighting: str

    def evaluate(self, quaternions):
        """Evaluate the continuous target, including crystal symmetry.

        Parameters
        ----------
        quaternions : array_like
            Unit sample-to-crystal quaternions, scalar first.

        Returns
        -------
        ndarray
            Orientation density in multiples of random density.
        """
        if self.components:
            return sum(w * component.evaluate(quaternions)
                       for w, component in zip(self.fractions, self.components))
        q = np.asarray(quaternions, float)
        if q.shape[-1:] != (4,) or not np.allclose(np.linalg.norm(q, axis=-1), 1.,
                                                   atol=1e-7, rtol=0):
            raise ValueError('Expected unit query quaternions')
        return np.ones(q.shape[:-1])


def _phase(value, phase):
    """Select a phase-specific value or reuse a common parameter.

    Parameters
    ----------
    value : object
        Common value or mapping keyed by phase ID.
    phase : int
        Physical phase ID.

    Returns
    -------
    object
        Parameter for this phase.
    """
    if isinstance(value, Mapping):
        if phase not in value:
            raise ValueError(f'Missing texture parameter for phase {phase}')
        return value[phase]
    return value


def _strata(mass, rng):
    """Draw a uniform quantile in each randomly ordered mass interval.

    Parameters
    ----------
    mass : ndarray
        Relative weights of the selected grains.
    rng : numpy.random.Generator
        Local random stream, advanced by this call.

    Returns
    -------
    ndarray
        Stratified quantiles in the original grain order.
    """
    order = rng.permutation(len(mass))
    widths = mass[order]/mass.sum()
    u = np.empty(len(mass))
    u[order] = np.cumsum(widths) - widths*rng.random(len(mass))
    return np.clip(u, 0., 1.)


def _sample(mass, power, rng):
    """Sample an isotropic cosine-power kernel around the identity.

    Parameters
    ----------
    mass : ndarray
        Grain weights within the component.
    power : float
        Exponent k in cos(theta/2)**(2*k). Zero gives Haar measure.
    rng : numpy.random.Generator
        Local random stream, advanced by this call.

    Returns
    -------
    ndarray
        Scalar-first unit quaternions. Under the kernel, sin(theta/2)**2
        has distribution Beta(3/2, k+1/2).
    """
    s2 = betaincinv(1.5, power+.5, _strata(mass, rng))
    z = 2*_strata(mass, rng)-1
    azimuth = 2*np.pi*_strata(mass, rng)
    r = np.sqrt(s2*(1-z*z))
    return np.column_stack((np.sqrt(1-s2), r*np.cos(azimuth), r*np.sin(azimuth),
                            np.sqrt(s2)*z))


def _generate(grains, symmetry, weighting, seed, backend, return_target, *,
              modes=None, unit='deg', single=False):
    """Build and discretize the continuous target separately for each phase.

    Parameters
    ----------
    grains : GrainTable
        Realized grain IDs, phase IDs and volumes.
    symmetry : str or dict
        Crystal point groups.
    weighting : str
        Grain mass convention, volume or grain.
    seed : int
        Seed for the local generator.
    backend : str or CrystalBackend
        Crystallographic service.
    return_target : bool
        Include the continuous phase distributions.
    modes : tuple, optional
        Centers, half-widths and fractions, or None for random texture.
    unit : str, optional
        Angular input unit, deg or rad.
    single : bool, optional
        Interpret centers and widths as a single component per phase.

    Returns
    -------
    OrientationAssignment or tuple
        Grain angles in radians and, if requested, the phase targets.
    """
    if not isinstance(grains, GrainTable):
        raise TypeError('Expected grains=model.grain_table()')
    if weighting not in ('volume', 'grain'):
        raise ValueError("Expected weighting='volume' or 'grain'")
    if unit not in ('deg', 'rad'):
        raise ValueError("Expected unit='deg' or 'rad'")
    service = get_backend(backend)
    rng = np.random.default_rng(seed)
    q = np.empty((len(grains.ids), 4))
    targets = {}
    for phase in np.unique(grains.phase_ids):
        group = _phase(symmetry, phase)
        operators = service.operators(group)
        rows = np.flatnonzero(grains.phase_ids == phase)
        rows = rows[np.argsort(grains.ids[rows])]
        mass = grains.volumes[rows] if weighting == 'volume' else np.ones(len(rows))
        mass = mass/mass.sum()
        components = []
        fractions = np.empty(0)
        if modes is None:
            q[rows] = _sample(mass, 0., rng)
        else:
            centers, widths, fractions = (np.asarray(_phase(v, phase), float) for v in modes)
            if single:
                centers, widths = centers[None], widths[None]
            if (centers.ndim != 2 or centers.shape[1] != 3 or not len(centers)
                    or not np.isfinite(centers).all()):
                raise ValueError('Expected a finite Bunge Euler triple for each center')
            n = len(centers)
            if unit == 'rad':
                widths = np.rad2deg(widths)
            if widths.shape != (n,) or not np.all((widths >= .001) & (widths < 180.)):
                raise ValueError('Each halfwidth must be in [0.001, 180) degrees or equivalent')
            if (fractions.shape != (n,) or not np.all(fractions >= 0)
                    or not np.isclose(fractions.sum(), 1., atol=1e-10, rtol=0)):
                raise ValueError('Expected nonnegative fractions summing to one, one per center')
            fractions = fractions/fractions.sum()
            # Allocate indivisible grains to the largest remaining deficit.
            # Randomize ties before processing large grains first.
            order = rng.permutation(len(rows))
            order = order[np.argsort(-mass[order], kind='stable')]
            deficit = fractions.copy()
            membership = np.empty(len(rows), int)
            for i in order:
                j = deficit.argmax()
                membership[i] = j
                deficit[j] -= mass[i]
            for j, center in enumerate(service.from_euler(centers, unit=unit)):
                components.append(PhaseODF(center[None], np.ones(1), group,
                                           widths[j], operators))
                mask = membership == j
                if mask.any():
                    delta = _sample(mass[mask], _kernel_power(widths[j]), rng)
                    q[rows[mask]] = left_multiply(delta, center)
        targets[int(phase)] = SyntheticODF(group, operators, tuple(components),
                                           fractions, weighting)
    assignment = OrientationAssignment(grains.ids, grains.phase_ids, service.to_euler(q))
    return (assignment, targets) if return_target else assignment


def random(*, grains, symmetry='m-3m', weighting='volume', seed=0, backend='orix',
           return_target=False):
    """Generate a uniform (Haar) texture with stratified orientation sampling.

    Parameters
    ----------
    grains : GrainTable
        Physical grains from a voxel or tetrahedral model.
    symmetry : str or dict, optional
        Point group name or one name per phase ID.
    weighting : str, optional
        Stratify by physical volume ('volume') or equally ('grain').
    seed : int, optional
        Local random seed. Input row order does not affect the result.
    backend : str or CrystalBackend, optional
        Crystallographic service.
    return_target : bool, optional
        Include a phase dictionary for plot_comparison.

    Returns
    -------
    OrientationAssignment or tuple
        Bunge angles in radians, optionally paired with the target dictionary.
        Assign to model.orientations explicitly to update an RVE.
    """
    return _generate(grains, symmetry, weighting, seed, backend, return_target)


def unimodal(*, grains, center, halfwidth, symmetry='m-3m', unit='deg',
             weighting='volume', seed=0, backend='orix', return_target=False):
    """Sample a de la Vallée Poussin texture about one ideal component per phase.

    Parameters
    ----------
    grains : GrainTable
        Physical grains from a voxel or tetrahedral model.
    center : array_like or dict
        Ideal Bunge Euler triple, optionally keyed by phase ID.
    halfwidth : float or dict
        Angular half-width at half maximum, optionally keyed by phase ID.
    symmetry : str or dict, optional
        Point group name or one name per phase ID.
    unit : str, optional
        Input units for both center and halfwidth, deg or rad.
    weighting : str, optional
        Stratify by physical volume ('volume') or equally ('grain').
    seed : int, optional
        Local random seed.
    backend : str or CrystalBackend, optional
        Crystallographic service.
    return_target : bool, optional
        Include a phase dictionary for plot_comparison.

    Returns
    -------
    OrientationAssignment or tuple
        Bunge angles in radians, optionally paired with the continuous targets.
        The input grain table is unchanged.
    """
    return _generate(grains, symmetry, weighting, seed, backend, return_target,
                     modes=(center, halfwidth, [1.]), unit=unit, single=True)


def multimodal(*, grains, centers, halfwidths, fractions, symmetry='m-3m', unit='deg',
               weighting='volume', seed=0, backend='orix', return_target=False):
    """Discretize a mixture of ideal components independently for each phase.

    Parameters
    ----------
    grains : GrainTable
        Physical grains from a voxel or tetrahedral model.
    centers : array_like or dict
        One Bunge Euler triple per component, optionally keyed by phase ID.
    halfwidths : array_like or dict
        Kernel half-widths in matching order, optionally keyed by phase ID.
    fractions : array_like or dict
        Nonnegative shares summing to one per phase. Whole grains are
        indivisible, so small components can be absent in small RVEs.
    symmetry : str or dict, optional
        Point group name or one name per phase ID.
    unit : str, optional
        Input units for centers and halfwidths, deg or rad.
    weighting : str, optional
        Interpret fractions as volume shares ('volume') or number shares
        ('grain'). The same weights stratify sampling within each mode.
    seed : int, optional
        Local random seed.
    backend : str or CrystalBackend, optional
        Crystallographic service.
    return_target : bool, optional
        Include a phase dictionary for plot_comparison.

    Returns
    -------
    OrientationAssignment or tuple
        Bunge angles in radians, optionally paired with the continuous targets.
        The input grain table is unchanged.
    """
    return _generate(grains, symmetry, weighting, seed, backend, return_target,
                     modes=(centers, halfwidths, fractions), unit=unit)
