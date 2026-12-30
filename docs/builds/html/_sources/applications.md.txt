(applications)=

# Applications

## From an EBSD map to a periodic steel RVE

How much of a measured microstructure survives reconstruction in a small
finite element mesh? This example uses a 316L electron backscatter
diffraction (EBSD) map to fit a synthetic grain population, builds a
conforming tetrahedral RVE and compares virtual sections with the map.
The second part assigns crystallographic texture to the same grains
and prepares a grid for a spectral solver.

Run the Python blocks in order from the repository root with Kanapy 7
installed. The map is included under `examples/fixtures`. For a fully
synthetic case and an Abaqus deck, see {doc}`usage`.

### Measure the reference map

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import kanapy as kn

out = Path("steel-results")
out.mkdir(exist_ok=True)
scan = kn.ebsd.read("examples/fixtures/ebsd_316L_500x500.ang")
grains = kn.ebsd.segment(scan, misorientation_deg=5.)
plan = kn.analysis.Plan2D.from_map(
    grains.labels, min_pixels=10, two_point=("same_grain",),
    lags=[(0, 0), (1, 0), (0, 1), (5, 0), (0, 5), (10, 0), (0, 10)])
observed = grains.measure(plan=plan)
print(len(observed.ids), "profiles,", observed.selected.sum(), "selected")
print("Junction counts", observed.topology["junction_counts"])
```

The reference run found 122 profiles and selected 81 for the
distribution fit. Profiles touching an invalid pixel or the window frame
can be incomplete. The default censoring policy excludes those profiles
from the fit while retaining valid pixels for contacts and two-point
statistics. The measured junction counts refer to planar pixel
neighbourhoods. A point where four regions meet in a map does not
establish the presence of a four-grain line in three dimensions.

Inspect the cleaned grain graph and the measured orientations on the same
reconstruction. The full graph includes contacts between phases. The
316L map has 309 contacts and a maximum of 17 neighbours.

```python
graph = grains.graph
print(graph.number_of_nodes(), graph.number_of_edges())
grains.plot_graph_overlay(show_ids=False)
grains.plot_histograms(iphase=0)
grains.plot_mo_map()
grains.plot_ipf_map()
grains.plot_ipf_key()
grains.plot_segmentation()
grains.plot_pf()
```

Here `iphase=0` selects the first retained phase. Histograms use the
established convex hull and ellipse fits. The section comparison below
uses pixel areas and moments consistently for both maps.

**Choices that affect comparisons**

| Option | Example | Interpretation |
| --- | --- | --- |
| `misorientation_deg` | `5.` | Threshold for connecting adjacent pixels during segmentation. Test sensitivity when many low-angle boundaries are present. |
| `min_pixels` | `10` | Smallest profile area in pixels admitted to the statistics. |
| `censor` | `"frame_or_mask"` | Exclude profiles clipped by the frame or mask. Set `"none"` to include them. |
| `two_point` | `("same_grain",)` | Measure the probability that two valid pixels belong to the same connected profile. Use `"same_parent"` to group disconnected profiles of the same source grain when parent IDs are known. Add `"phase"` for phase-pair probabilities. |
| `lags` | `(5, 0)`, `(0, 5)` | Row and column offsets in pixels. Comparing both directions can reveal directional differences in grain morphology. |

### Infer a target and morph the mesh

```python
parameters = kn.analysis.MicrostructureParameters.from_report(
    observed, diameter_bounds=(8., 19.), aspect_bounds=(1., 3.5))
target = parameters.to_target()
box = kn.Domain.cube(50., unit="um", periodic=True)
model = kn.generate(target, domain=box, method="tet", seed=101,
                    options=kn.tet.Options(max_steps=30, size_variance=.0016))
print(model.result.status, len(model.result.history) - 1, "accepted steps")
print("Number of grains", len(model.grain_table().ids))
```

A planar section alone cannot determine a unique 3D population.
`infer_3d` fits log moments and axial tilt, then estimates a 3D target
under assumptions about the out-of-plane dimension. Check the
`depth_power` model in the {ref}`v7-api` when you have information about
that dimension. The bounds on equivalent diameter (µm) and aspect ratio
are modelling choices here. They limit the tails of the requested laws.

The example produced a 54-grain mesh and stopped at 30 accepted steps.
The solver adjusts node positions while preserving grain connectivity.
Neighbour counts and two-point probabilities therefore provide useful
independent checks on the starting topology and the resulting grain shapes.

### Compare virtual sections with the map

Use the same measurement plan for the measured and simulated images.
Section offsets are in µm along the plane normal. Here the EBSD window
extends beyond a 50 µm cube, so the sampler repeats the periodic RVE.
Adjacent copies are correlated. Tiling and parallel sections can count
the same grain repeatedly.
Use independent realizations to estimate variability.

```python
sections = kn.analysis.sections(model, plan=plan, offsets_um=[7., 23., 39.],
                                tile=True)
score = kn.analysis.compare(observed, sections, plan=plan)
print("Diameter sample counts", score["diameter_support"])
print("Log diameter distance", score["log_diameter_w1"])
print("Degree total variation", score["degree_total_variation"])
print("Same-grain RMSE", score["two_point_rmse"]["same_grain"])
fig, axes = kn.analysis.plot_comparison(observed, sections)
fig.savefig(out / "steel-distributions.png", dpi=160)
plt.show()
```

```{figure} /figs/steel-distributions.png
:alt: Observed and simulated cumulative fractions by diameter, aspect ratio and neighbour count.

At each horizontal value, the step height gives the fraction of
selected profiles at or below it. The simulated profiles have a
narrower range of sizes and shapes than the observations.
```

The measured diameter distribution extends beyond 100 µm. This small
cell with a bounded target cannot represent that tail. In the example
the log-diameter Wasserstein distance was about 0.63 and the neighbour
count total variation was 0.60. Both would be zero for identical
empirical distributions. Before increasing the iteration budget,
try a larger cell and wider physically justified bounds. Recompute
the scores for each seed and check whether the discrepancies persist.

### Finite sections and different window sizes

If the measured window exceeds a finite RVE, crop the reference and
measure it again. Keep the full EBSD observation for estimating the
generation target.

```python
# finite_model is a non-periodic tet or voxel RVE
fitted = plan.fit(finite_model.domain)
reference = kn.analysis.measure(fitted.window, plan=fitted)
cuts = kn.analysis.sections(finite_model, plan=fitted, offsets_um=[7., 23., 39.])
score = kn.analysis.compare(reference, cuts, plan=fitted)
print("Selected profiles in reference and pooled cuts", score["diameter_support"])
fig, axes = kn.analysis.plot_comparison(reference, cuts, kind="density", bins=12)
```

The fit takes a central rectangle of whole pixels along positive coordinate
axes, preserving pitch, validity mask and phase labels. It never enlarges
the observation. The simulated window starts at the lower box corner.
Choose offsets inside the domain. For an oblique plane, supply a suitable
window and origin explicitly. A smaller field of view can leave few
complete profiles after censoring. Check support before interpreting a
score. Two-point lags without overlapping pixels have zero support.

### Compare whole grains with fitted laws

```python
fig, axes = kn.analysis.plot_comparison(model, target, target_dimension=2,
                                         kind="density", bins=15)
fig, axes = kn.analysis.plot_comparison(model, target, target_dimension=3)
fig, axes = kn.analysis.plot_comparison(model, observed, kind="density")
```

The default is a cumulative number fraction (`kind="cdf"`). Density
plots use shared histogram edges for each quantity. Each population
integrates to one. Neighbour counts use unit-width bins and tilt is
expressed per degree. A vertical line represents a point mass.
The fitted 2D option requires a target containing the original planar fit.
It excludes the generation cutoffs and retains the physical lower bound
of one on aspect ratios. The default 3D option applies the target bounds.

Whole-grain diameter is volume-equivalent and profile diameter is
area-equivalent. A mixed-dimensional overlay helps illustrate sectioning
effects. Use matched planar measurements for quantitative validation.

## Assign texture and inspect orientations

Fit a phase-specific orientation distribution to the measured pixels.
Reduce it using the actual grain volumes, then assign one orientation per
grain. The phase IDs and crystal symmetries must match between map and
model. This single-phase example uses phase 0.

```python
odf = kn.texture.fit(scan.orientations)
table = model.grain_table()
support = kn.texture.reduce(odf, grains=table, seed=101)
model.orientations = kn.texture.assign(support, grains=table, seed=101)
rgb = kn.texture.ipf_colors(model.orientations,
                            symmetries=scan.orientations.symmetries)
palette = dict(zip(model.orientations.ids, rgb))
fig, ax = kn.plot(model, colors=palette, cutaway=True, edge_alpha=.1)
fig.savefig(out / "steel-ipf.png", dpi=160)
plt.show()
kn.export(model, out / "steel.vtu")
```

```{figure} /figs/steel-ipf.png
:alt: Tetrahedral steel RVE coloured by the inverse pole figure for sample z.
:width: 65%

Inverse pole figure colours encode the crystal direction parallel
to the sample z axis. Similar colours can occur on distinct grains.
Use the grain-ID view in {doc}`usage` to check boundaries.
```

Open `steel.vtu` in ParaView to examine the native elements and the
per-cell grain, phase and Bunge angle fields. The texture describes
crystal rotations independently of the shape tilt used during morphing.

### Synthetic textures without an EBSD map

Choose one of three assignments. Replace `mixture` with `uniform`
or `goss` to inspect either of the other targets.

```python
settings = dict(grains=model.grain_table(), symmetry="m-3m", seed=101,
                weighting="volume", return_target=True)
uniform = kn.texture.random(**settings)
goss = kn.texture.unimodal(center=[0, 45, 0], halfwidth=7.5, **settings)
mixture = kn.texture.multimodal(
    centers=[[0, 45, 0], [90, 35, 45]], halfwidths=[7.5, 10.],
    fractions=[0.6, 0.4], **settings)
model.orientations, texture_target = mixture
fig, axes = kn.texture.plot_comparison(model, texture_target, halfwidth_deg=5)
plt.show()
```

Random orientations follow the uniform rotation distribution. Each ideal
component uses a de la Vallée Poussin kernel about a Bunge Euler triple.
The default input unit is degrees for both centers and angular half-widths
at half maximum. Use `unit="rad"` for radian inputs. Returned assignments
always store radians. Without `return_target=True` each generator returns
only the assignment.

By default, the largest grains are allocated first to the component with
the largest remaining volume deficit. Sampling within each component is
stratified by volume. Whole grains limit the attainable fractions, especially
for small RVEs. Use `weighting="grain"` for fractions by count. For
multiphase RVEs, specify symmetry and component parameters by phase ID
and select one `phase` in the comparison.

The upper row shows the target and the lower row shows the grain texture.
Both use the same scale in multiples of random density. The reported relative
ODF L² error uses importance sampling over orientation space. Its value
depends on the smoothing half-width applied to the realized grains.
Use the same smoothing width when comparing RVEs.

## Transfer the same RVE to a spectral grid

Sample this assigned mesh on a regular grid and check for missing
grain IDs before exporting a MiMeDat microstructure snapshot.

```python
shape = (40, 40, 40)
labels = model.sample_grid(shape)
errors = kn.analysis.sampling_errors(model, labels)
if errors["lost_ids"].size:
    raise ValueError("Increase the sampling resolution")
kn.export(model, out / "steel.json", shape=shape, time=0.)
```

The snapshot carries the time, phase and orientation assignments.
Use the solver's input convention for material data and loading.
To check spatial resolution, refine the grid and compare
`errors["residual"]` with the native grain volumes. For a separately
packed voxel model, follow {ref}`spectral-grid`. Both models support
the same measurement plan and section comparison.

To isolate the effect of sampling, build a voxel model from the sampled
IDs and compare its grain geometry with the tetrahedral mesh.

```python
sampled = kn.voxel.VoxelRVE(labels, box, model.phases,
                            orientations=model.orientations)
native_stats = kn.analysis.measure(model)
grid_stats = kn.analysis.measure(sampled)
print("Median aspect ratio", np.median(native_stats.aspect),
      np.median(grid_stats.aspect))
print("Mean neighbours", native_stats.degrees.mean(), grid_stats.degrees.mean())
```

Thin contacts can disappear on a coarse grid. Check how the neighbour
counts change as you refine the grid, even when every grain survives.
