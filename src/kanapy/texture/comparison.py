"""Phase-resolved orientation density diagnostics and equal-area pole figures."""
import numpy as np
from scipy.spatial.transform import Rotation

from .._crystal import get_backend
from .distribution import PhaseODF, _kernel_power
from .synthetic import SyntheticODF, _sample


def _rotation(q):
    """Convert backend quaternions to SciPy rotations.

    Parameters
    ----------
    q : ndarray
        Scalar-first unit quaternions.

    Returns
    -------
    Rotation
        Sample-to-crystal rotations.
    """
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def _components(odf):
    """Enumerate kernels of a single-phase distribution.

    Parameters
    ----------
    odf : PhaseODF or SyntheticODF
        Discrete support or synthetic mixture.

    Returns
    -------
    iterable
        Fraction and kernel pairs, empty for uniform texture.
    """
    if isinstance(odf, PhaseODF):
        return [(1., odf)]
    return list(zip(odf.fractions, odf.components))


def _probes(odf, n, rng):
    """Draw probes from the density for symmetry-invariant integration.

    Parameters
    ----------
    odf : PhaseODF or SyntheticODF
        Sampling distribution.
    n : int
        Number of probes.
    rng : numpy.random.Generator
        Local random stream, advanced by this call.

    Returns
    -------
    ndarray
        Scalar-first unit quaternion samples.
    """
    kernels = _components(odf)
    if not kernels:
        return _sample(np.ones(n), 0., rng)
    result = []
    counts = rng.multinomial(n, [w for w, _ in kernels])
    for count, (_, kernel) in zip(counts, kernels):
        if count:
            rows = rng.choice(len(kernel.weights), count, p=kernel.weights)
            delta = _sample(np.ones(count), _kernel_power(kernel.halfwidth_deg), rng)
            q = _rotation(kernel.quaternions[rows]) * _rotation(delta)
            result.append(q.as_quat()[:, [3, 0, 1, 2]])
    return np.vstack(result)


def _densities(model, target, phase, weighting, halfwidth_deg, backend):
    """Build the realized density using the target phase and symmetry.

    Parameters
    ----------
    model : TetRVE or VoxelRVE
        Model carrying a grain orientation assignment.
    target : dict
        Target distribution for each phase.
    phase : int or None
        Phase to compare, required for multiphase models.
    weighting : str or None
        Volume or equal grain weighting, defaulting to the target convention.
    halfwidth_deg : float
        Kernel half-width for the realized distribution in degrees.
    backend : str or CrystalBackend
        Crystallographic service.

    Returns
    -------
    tuple
        Phase ID, reference ODF and smoothed grain ODF.
    """
    table = model.grain_table()
    if model.orientations is None:
        raise ValueError('Assign model.orientations before comparing textures')
    if phase is None:
        if len(np.unique(table.phase_ids)) != 1:
            raise ValueError('Select a phase for a multiphase RVE')
        phase = int(table.phase_ids[0])
    mask = table.phase_ids == phase
    if not mask.any() or phase not in target:
        raise ValueError(f'Missing grain or target data for phase {phase}')
    ref = target[phase]
    if not isinstance(ref, (SyntheticODF, PhaseODF)):
        raise TypeError('Expected synthetic or fitted phase ODFs')
    if weighting is None:
        weighting = getattr(ref, 'weighting', 'volume')
    if weighting not in ('volume', 'grain'):
        raise ValueError("Expected weighting='volume' or 'grain'")
    if not .001 <= halfwidth_deg < 180.:
        raise ValueError('Invalid realized ODF halfwidth_deg')
    weights = table.volumes[mask] if weighting == 'volume' else np.ones(mask.sum())
    assignment = model.orientations
    q = get_backend(backend).from_euler(assignment.aligned(table)[mask], unit=assignment.unit)
    return phase, ref, PhaseODF(q, weights/weights.sum(), ref.symmetry,
                                halfwidth_deg, ref.operators)


def _error(ref, actual, seed):
    """Estimate relative L2 error with a balanced mixture importance proposal.

    Parameters
    ----------
    ref, actual : PhaseODF or SyntheticODF
        Normalized orientation densities for the same phase.
    seed : int
        Seed for the integration probes.

    Returns
    -------
    float
        Estimated relative L2 error over normalized rotation space.
    """
    rng = np.random.default_rng(seed)
    q = np.vstack([_probes(odf, 256, rng) for odf in (ref, actual)])
    a, b = ref.evaluate(q), actual.evaluate(q)
    # The proposal density is (a+b)/2. The constant cancels in the ratio.
    return float(np.sqrt(np.sum((a-b)**2/(a+b))/np.sum(a*a/(a+b))))


def _pole_density(odf, pole, grid):
    """Project the rotational kernels analytically onto antipodal poles.

    Parameters
    ----------
    odf : PhaseODF or SyntheticODF
        Normalized orientation density.
    pole : ndarray
        Crystal direction in Cartesian crystal coordinates.
    grid : ndarray
        Unit directions in the specimen hemisphere.

    Returns
    -------
    ndarray
        Pole density in multiples of random density. Marginalizing over
        rotations about a pole gives (k+1) times ((1+cos(theta))/2)**k.
    """
    kernels = _components(odf)
    if not kernels:
        return np.ones(len(grid))
    equiv = _rotation(odf.operators).apply(pole/np.linalg.norm(pole))
    # Symmetry duplicates and antipodes have identical projected kernels.
    equiv = np.unique(np.round(np.vstack((equiv, -equiv)), 12), axis=0)
    equiv = equiv[:len(equiv)//2]
    density = np.zeros(len(grid))
    for fraction, kernel in kernels:
        k = _kernel_power(kernel.halfwidth_deg)
        rotation = _rotation(kernel.quaternions).inv().as_matrix()
        directions = (rotation @ equiv.T).transpose(0, 2, 1).reshape(-1, 3)
        mass = np.repeat(kernel.weights, len(equiv))*fraction/len(equiv)
        for start in range(0, len(mass), 256):
            block = slice(start, start+256)
            dot = np.clip(grid @ directions[block].T, -1., 1.)
            values = ((1+dot)/2)**k + ((1-dot)/2)**k
            density += ((k+1)/2)*(values @ mass[block])
    return density


def plot_comparison(model, target, *, phase=None, weighting=None, halfwidth_deg=5.,
                    poles=((1, 0, 0), (1, 1, 0), (1, 1, 1)), seed=0, backend='orix'):
    """Compare target and realized pole figures on a shared linear scale.

    Parameters
    ----------
    model : TetRVE or VoxelRVE
        RVE with model.orientations assigned.
    target : dict
        Phase ODFs from a generator with return_target=True or texture.fit.
    phase : int, optional
        Physical phase ID. Required for multiphase models.
    weighting : str, optional
        Use 'volume' or 'grain'. Defaults to the synthetic target weighting
        or volume weighting for an EBSD reference.
    halfwidth_deg : float, optional
        Smoothing half-width of the realized grain ODF in degrees. The
        continuous target retains its specified widths.
    poles : array_like, optional
        Nonzero Cartesian crystal vectors, one per column. Defaults to
        the cubic 100, 110 and 111 families.
    seed : int, optional
        Seed for estimating relative ODF L2 error with 512 importance probes.
    backend : str or CrystalBackend, optional
        Crystallographic service.

    Returns
    -------
    tuple
        Matplotlib figure and a 2-by-N axes array. The top row is the
        target. Equal-area projections put specimen Z at the center,
        X at right and Y at the top. The model is unchanged.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    phase, ref, actual = _densities(model, target, phase, weighting, halfwidth_deg, backend)
    poles = np.atleast_2d(np.asarray(poles, float))
    if (poles.ndim != 2 or poles.shape[1] != 3 or not len(poles)
            or not np.isfinite(poles).all() or not np.all(np.linalg.norm(poles, axis=1))):
        raise ValueError('Expected nonzero finite three-component poles')
    error = _error(ref, actual, seed)
    x, y = np.meshgrid(*[np.linspace(-1., 1., 81)]*2)
    r2 = x*x+y*y
    # Pad the rim for bilinear interpolation before clipping to the disk.
    mask = r2 <= 1.10
    edge = 1. + 1./(len(x)-1)
    scale = np.sqrt(2-r2[mask])
    grid = np.column_stack((x[mask]*scale, y[mask]*scale, 1-r2[mask]))
    maps = np.full((2, len(poles), *x.shape), np.nan)
    for i, density in enumerate((ref, actual)):
        for j, pole in enumerate(poles):
            maps[i, j][mask] = _pole_density(density, pole, grid)
    fig, axes = plt.subplots(2, len(poles), figsize=(3*len(poles)+1.4, 6.4),
                             squeeze=False, layout='constrained')
    vmax = np.nanmax(maps)
    for (i, j), ax in np.ndenumerate(axes):
        image = ax.imshow(maps[i, j], origin='lower', extent=(-edge, edge, -edge, edge),
                          interpolation='bilinear',
                          vmin=0., vmax=vmax, cmap='viridis')
        circle = Circle((0, 0), 1., fill=False, lw=.8, color='0.25')
        ax.add_patch(circle)
        image.set_clip_path(circle)
        ax.set(xticks=[], yticks=[], frame_on=False)
        if i == 0:
            ax.set_title('[' + ' '.join(f'{v:g}' for v in poles[j]) + ']')
        if j == 0:
            ax.set_ylabel(('Target', 'Realized')[i], fontsize=12)
    fig.colorbar(image, ax=axes, label='Multiples of random density', shrink=.8)
    fig.suptitle(f'Phase {phase} · {ref.symmetry}     Relative ODF L² error ≈ {error:.1%}'
                 f'     Grain smoothing {halfwidth_deg:g}°')
    return fig, axes
