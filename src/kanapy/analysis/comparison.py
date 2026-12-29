"""Distribution comparisons and explicitly model-dependent stereology."""
from collections.abc import Mapping

import numpy as np
from scipy.special import i0e, i1e
from scipy.optimize import brentq
from scipy.stats import wasserstein_distance

from .grain_statistics import axis_measures, ebsd_target, inverse_cdf, native_target
from .geometry import Report, measure


def _rows(reports, name, phase):
    """Collect valid observations of one descriptor.

    Parameters
    ----------
    reports : iterable
        Measurement reports to pool.
    name : str
        Numeric report attribute to extract.
    phase : int
        Restrict measurements to this phase ID, or use all phases when omitted.

    Returns
    -------
    ndarray
        Selected finite values pooled across reports.
    """
    values = []
    for report in reports:
        mask = report.selected
        if phase is not None:
            if report.phase_ids is None:
                raise ValueError('Phase-specific statistics require phase IDs')
            mask = mask & (report.phase_ids == phase)
        values.append(getattr(report, name)[mask])
    result = np.concatenate(values)
    return result[np.isfinite(result)]


def _compare(reference, samples, phase):
    """Compare selected measurements within one phase or across phases.

    Parameters
    ----------
    reference : Report
        Observed population.
    samples : iterable
        Reports of the candidate population.
    phase : int
        Restrict measurements to this phase ID, or use all phases when omitted.

    Returns
    -------
    dict
        Support counts and distribution discrepancies for the requested phase.
    """
    result = {}
    for key in ('diameter', 'aspect', 'tilt', 'degrees'):
        x, y = _rows([reference], key, phase), _rows(samples, key, phase)
        result[key+'_support'] = (len(x), len(y))
        supported = len(x) and len(y)
        if key == 'tilt':
            result['tilt_moment_error'] = (float(abs(np.exp(2j*x).mean()-np.exp(2j*y).mean()))
                                           if supported else np.nan)
        elif key == 'degrees':
            counts = {int(k): (int((x == k).sum()), int((y == k).sum())) for k in np.union1d(x, y)}
            result['degree_counts'] = counts
            result['degree_total_variation'] = (.5*sum(abs(a/len(x)-b/len(y)) for a, b in counts.values())
                                                if supported else np.nan)
        else:
            result['log_'+key+'_w1'] = (wasserstein_distance(np.log(x), np.log(y))
                                        if supported else np.nan)
    return result


def compare(observed, candidate, *, plan=None):
    """Compare one observation to one RVE or correlated sections of one RVE.

    Pool selected profiles within a realization. Call once per independent
    realization for uncertainty estimates. W1 uses natural logarithms.
    Unsupported metrics return NaN with their support counts.

    Parameters
    ----------
    observed : Report
        Reference profile or grain measurements.
    candidate : Report or iterable
        One measured population or several parallel sections.
    plan : Plan2D, optional
        Window, censoring, minimum profile size and pair statistics.

    Returns
    -------
    dict
        Sample counts, distribution errors and available phase and correlation metrics.
    """
    samples = (candidate,) if isinstance(candidate, Report) else tuple(candidate)
    if not samples or any(r.dimension != observed.dimension or r.unit != observed.unit for r in samples):
        raise ValueError('Expected reports of matching dimension and unit')
    if observed.dimension == 2:
        from .geometry import Plan2D
        plan = plan or Plan2D.from_map(observed.image, censor=observed.topology['censor'],
                                       min_pixels=observed.topology['min_pixels'])
        for report in (observed, *samples):
            plan.check(report.image)
            if (report.topology['censor'] != plan.censor or
                    report.topology['min_pixels'] != plan.min_pixels):
                raise ValueError('Censoring and minimum profile size must agree')
    result = _compare(observed, samples, None)
    result['sections'] = len(samples)
    if observed.phase_ids is not None and all(r.phase_ids is not None for r in samples):
        phases = np.unique(np.concatenate([r.phase_ids for r in (observed, *samples)]))
        result['by_phase'] = {int(p): _compare(observed, samples, p) for p in phases}
    ref = observed.correlations
    if ref is not None:
        curves = [r.correlations for r in samples]
        if any(c is None or c.wrap != ref.wrap or not np.array_equal(c.lags, ref.lags)
               or c.probabilities.keys() != ref.probabilities.keys() for c in curves):
            raise ValueError('Expected matching correlation lags, statistics and phase IDs')
        weights = np.array([c.support for c in curves])
        total = weights.sum(axis=0)
        valid = (ref.support > 0) & (total > 0)
        result['paired_lags'] = int(valid.sum())
        errors = {}
        for key, values in ref.probabilities.items():
            pooled = np.array([c.probabilities[key] for c in curves])[:, valid]
            mean = np.nansum(pooled*weights[:, valid], axis=0)/total[valid]
            errors[key] = float(np.sqrt(np.mean((values[valid]-mean)**2))) if valid.any() else np.nan
        result['two_point_rmse'] = errors
    return result


def infer_3d(report, *, model='log_moment', depth_power=0., phase_id=None,
             diameter_bounds=(0, None), aspect_bounds=(1, None)):
    """Fit one phase by log moments with doubled-angle von Mises tilt.

    Diameter bounds and returned target lengths are in micrometres. The
    measured plane defines the local xy frame. An unresolved tilt sample
    yields a uniform law. Concentration is capped at 1e4 for aligned axes.

    Parameters
    ----------
    report : Report
        Planar measurements with profile selection and map calibration.
    model : str, optional
        Stereological model, currently log_moment.
    depth_power : float, optional
        Exponent of the aspect ratio for the out-of-plane axis, from zero to one.
    phase_id : int, optional
        Restrict measurements to this phase ID, or use all phases when omitted.
    diameter_bounds : tuple, optional
        Lower and upper 3D equivalent diameters in micrometres.
    aspect_bounds : tuple, optional
        Lower and upper bounds on the 3D major/minor ratio.

    Returns
    -------
    dict
        Inferred 3D laws with the original profile fit and measurement metadata.
    """
    if model != 'log_moment':
        raise ValueError('Expected a planar report and log_moment model')
    diameter, aspect, tilt, metadata = _fit_profiles(report, phase_id)
    target = ebsd_target(diameter, aspect, tilt, diameter_bounds, aspect_bounds, depth_power)
    target['provenance'].update(metadata)
    return target


def _fit_profiles(report, phase_id):
    """Fit a selected planar population in micrometres.

    Parameters
    ----------
    report : Report
        Planar measurements with profile selection and map calibration.
    phase_id : int
        Restrict measurements to this phase ID, or use all phases when omitted.

    Returns
    -------
    tuple
        Diameter and aspect lognormal fits, axial tilt law and selection metadata.
    """
    if report.dimension != 2:
        raise ValueError('Expected a planar report and log_moment model')
    if phase_id is None and report.phase_ids is not None and np.unique(report.phase_ids).size > 1:
        raise ValueError('Select a phase_id for inference from a multiphase map')
    d = _rows([report], 'diameter', phase_id)*{'um': 1., 'mm': 1e3, 'm': 1e6}[report.unit]
    if not len(d):
        raise ValueError('No selected profiles for inference')
    r = _rows([report], 'aspect', phase_id)
    tilt = _rows([report], 'tilt', phase_id)
    moment = np.mean(np.exp(1j*(2*tilt-np.pi))) if len(tilt) else 0j
    bound = 1.e4
    if abs(moment) >= i1e(bound)/i0e(bound):
        kappa = bound
    else:
        kappa = brentq(lambda k: i1e(k)/i0e(k)-abs(moment), 0., bound)

    def log_params(x):
        """Fit an unshifted lognormal law by log moments.

        Parameters
        ----------
        x : array_like
            Positive number-weighted measurements.

        Returns
        -------
        list
            Log standard deviation, zero location and geometric mean.
        """
        return [np.log(x).std(), 0., np.exp(np.log(x).mean())]

    metadata = dict(profile_count=len(d), tilt_count=len(tilt),
                    plane_basis=report.image.basis.tolist(),
                    min_pixels=report.topology['min_pixels'],
                    censor=report.topology['censor'],
                    phase_id=None if phase_id is None else int(phase_id))
    return log_params(d), log_params(r), [kappa, np.angle(moment)], metadata


def _target_curve(target, key, density):
    """Condition the continuous laws on their physical support.

    Parameters
    ----------
    target : dict
        Number-weighted three-dimensional target laws and provenance.
    key : str
        Descriptor to evaluate, diameter, aspect or tilt.
    density : bool
        Evaluate densities instead of cumulative probabilities.

    Returns
    -------
    tuple
        Abscissae and ordinates, with None for a density point mass.
    """
    from scipy.stats import lognorm, vonmises
    from .grain_statistics import _interval, _mass

    if key == 'tilt':
        kappa, phase = target['om_param']
        theta = np.linspace(0., np.pi, 1001)
        law = vonmises(kappa, loc=phase)
        if density:
            y = law.pdf(2*theta-np.pi)*np.pi/90  # per degree of axial tilt
        else:
            y = law.cdf(2*theta-np.pi)
            y -= y[0]
        return np.degrees(theta), y

    params = target['gs_param' if key == 'diameter' else 'ar_param']
    sigma, loc, scale = params
    if not sigma:
        return np.array([loc+scale]*2), None if density else [0., 1.]
    p = np.linspace(.001, .999, 999)
    x = inverse_cdf(target, p)[int(key == 'aspect')]
    if not density:
        return x, p
    bounds = target[key+'_bounds']
    # Include physical cutoffs close to the visible quantiles. Avoid
    # letting negligible lognormal tails dominate the horizontal scale.
    lo, hi = bounds
    span = x[-1]-x[0]
    if x[0]-lo < .1*span:
        x = np.r_[lo, x]
    if hi is not None and hi-x[-1] < .1*span:
        x = np.r_[x, hi]
    mass = _mass(*_interval(params, bounds))
    return x, lognorm.pdf(x, sigma, loc=loc, scale=scale)/mass


def _grain_groups(models, unit):
    """Normalize the grain populations used for plotting.

    Parameters
    ----------
    models : object
        Native RVE, 3D report or mapping of labels to either.
    unit : str
        Required length unit of the target.

    Returns
    -------
    list
        Legend labels paired with compatible report groups.
    """
    if not isinstance(models, Mapping):
        models = {'Model': models}
    if not models:
        raise ValueError('Provide at least one RVE or report')
    groups = []
    for label, model in models.items():
        report = model if isinstance(model, Report) else measure(model)
        if report.dimension != 3 or report.unit != unit:
            raise ValueError('Expected a 3D grain report in the target length unit')
        groups.append((f'{label} (3D)', [report]))
    return groups


def plot_comparison(observed, candidate, *, kind='cdf', bins='auto', target_dimension=None):
    """Compare number-weighted CDFs or densities and return a figure and three axes.

    Use plot_comparison(model, target) for a native RVE or 3D report and
    a law from native_target or infer_3d. Set target_dimension=2 for the
    original planar fit stored by infer_3d. Alternatively pass a measured
    2D report directly as the target. A mapping of names to models overlays
    several runs. Mixed-dimensional plots are descriptive only.

    For two like-dimensional reports or an observation and a sequence of
    virtual sections, compare diameter, aspect and neighbour count.
    With kind='density', empirical histograms share bin edges per panel.
    bins accepts a positive integer or a NumPy bin selection rule.
    Neighbours use unit bins. Tilt densities are per degree.

    Parameters
    ----------
    observed : object
        Reference report, native RVE or labelled mapping of RVEs.
    candidate : object
        Section reports, measured reference or target distribution.
    kind : str, optional
        Plot cumulative fractions (cdf) or normalized density (density).
    bins : int or str, optional
        Histogram bin count or NumPy bin selection rule.
    target_dimension : int, optional
        Select the stored planar fit (2) or native laws (3).

    Returns
    -------
    tuple
        Matplotlib figure and axes containing the plot.
    """
    import matplotlib.pyplot as plt

    if kind not in ('cdf', 'density'):
        raise ValueError("Expected kind='cdf' or 'density'")
    density = kind == 'density'
    if density and not (isinstance(bins, str) or
                        (isinstance(bins, (int, np.integer)) and bins > 0)):
        raise ValueError('Expected a positive bin count or a histogram bin rule')
    target = None
    from .parameters import MicrostructureParameters
    if isinstance(candidate, MicrostructureParameters):
        candidate = candidate.to_target()
    if isinstance(candidate, Mapping):
        target = candidate
        unit = target['provenance']['length_unit']
        dimension = 3 if target_dimension is None else target_dimension
        if dimension == 2:
            fit = target['provenance'].get('measured_2d')
            if fit is None:
                raise ValueError('No measured 2D fit stored in this target')
            # The 3D generation cutoffs do not apply to the observed profiles.
            target = native_target(**fit)
        elif dimension != 3:
            raise ValueError('Expected target_dimension 2 or 3')
        groups = _grain_groups(observed, unit)
        names = ('diameter', 'aspect', 'tilt')
    elif isinstance(candidate, Report) and (
            not isinstance(observed, Report) or observed.dimension == 3 and candidate.dimension == 2
            or target_dimension is not None):
        dimension = candidate.dimension
        if target_dimension is not None and target_dimension != dimension:
            raise ValueError('Expected target_dimension to match the supplied report')
        unit = candidate.unit
        groups = [(f'Observed ({dimension}D)', [candidate])] + _grain_groups(observed, unit)
        names = ('diameter', 'aspect', 'tilt')
    else:
        if target_dimension is not None:
            raise ValueError('Specify target_dimension only for model versus target plots')
        samples = (candidate,) if isinstance(candidate, Report) else tuple(candidate)
        compare(observed, samples)
        unit = observed.unit
        groups = [('Observed', [observed]), ('Model', samples)]
        names = ('diameter', 'aspect', 'degrees')

    titles = dict(diameter=f'Equivalent diameter ({unit})', aspect='Aspect ratio',
                  tilt='Axial tilt (°)', degrees='Neighbours')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=not density, layout='constrained')
    for ax, key in zip(axes, names):
        series = [(label, _rows(reports, key, None)) for label, reports in groups]
        if target is not None and 'axis_lengths' in target and key != 'tilt':
            values = axis_measures(target)[int(key == 'aspect')]
            series.insert(0, ('Target (3D)', values))
        elif target is not None:
            x, y = _target_curve(target, key, density)
            style = dict(color='0.2', linestyle='--', linewidth=2)
            label = f'Target ({dimension}D)'
            if y is None:
                ax.axvline(x[0], label=label+' point mass', **style)
            else:
                ax.plot(x, y, label=label, **style)
        if key == 'tilt':
            series = [(label, np.degrees(x)) for label, x in series]
        if density:
            pooled = np.concatenate([x for _, x in series])
            if key == 'degrees':
                edges = np.arange(pooled.max(initial=0)+2)-.5
            else:
                edges = np.histogram_bin_edges(pooled, bins=bins)
                if key == 'tilt':
                    edges = np.linspace(0., 180., len(edges))
        for label, values in series:
            n = len(values)
            if not n:
                continue
            label = f'{label} (n={n})'
            if density:
                heights, _ = np.histogram(values, bins=edges, density=True)
                ax.stairs(heights, edges, label=label, linewidth=1.6)
            else:
                values = np.sort(values)
                ax.step(np.r_[values[0], values], np.arange(n+1)/n, where='post', label=label)
        ax.set_xlabel(titles[key])
        if density:
            ax.set_ylim(bottom=0)
            ax.set_ylabel('Probability mass' if key == 'degrees' else 'Probability density')
        else:
            ax.set_ylim(-.015, 1.015)
        ax.grid(alpha=.2)
        if key == 'tilt' and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize='small', loc='best')
    if not density:
        axes[0].set_ylabel('Cumulative number fraction')
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize='small')
    return fig, axes


def sampling_errors(rve, labels):
    """Compare a full-domain orthogonal xyz raster to native grain volumes.

    Missing grains retain their exact volume with a zero sampled volume.
    Signed residuals are sampled minus native in the cube of the domain unit.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    labels : ndarray
        Integer grain IDs on a full-domain xyz raster.

    Returns
    -------
    dict
        Native and sampled volumes, residuals, lost grains and phase totals.
    """
    labels = np.asarray(labels)
    if labels.ndim != 3 or labels.dtype.kind not in 'iu' or labels.size == 0:
        raise ValueError('Expected a nonempty xyz integer grid')
    table = rve.grain_table()
    ids, counts = np.unique(labels, return_counts=True)
    unknown = np.setdiff1d(ids, table.ids)
    if len(unknown):
        raise ValueError(f'Unknown sampled grain IDs {unknown}')
    by_id = dict(zip(ids, counts))
    volumes = np.array([by_id.get(g, 0) for g in table.ids])*np.prod(rve.domain.size)/labels.size
    delta = volumes-table.volumes
    phases = {int(p): float(delta[table.phase_ids == p].sum()) for p in np.unique(table.phase_ids)}
    return dict(ids=table.ids, unit=table.unit+'^3', native=table.volumes, sampled=volumes,
                residual=delta, phase_residual=phases, lost_ids=table.ids[volumes == 0],
                lost_volume=float(table.volumes[volumes == 0].sum()))
