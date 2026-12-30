# Methods and model assumptions

Kanapy supports two ways to construct an RVE. The tetrahedral method adjusts
the shape of grains in a shared surface mesh. The voxel method packs
ellipsoids and assigns grid cells to grains. You can measure both models
using the same grain statistics. See {doc}`applications` for the choice of
discretization and {doc}`usage` for executable examples.

## Reconstruct EBSD grains

For scans from `kn.ebsd.read()`, `kn.ebsd.segment(scan)` runs the
established `build_ebsd_graph` workflow on the loaded measurements.
It uses the original confidence indices, phase information and grid.
The defaults retain phases occupying at least 3% of the measurements
and use a five-degree local misorientation threshold. Supply
`config=kn.EBSDGraphConfig(...)` for the cleanup options below.
An explicit `misorientation_deg` or `min_phase_fraction` overrides the
corresponding configuration value.

Use `method="local"` to reproduce the earlier connected components
segmentation. This is the default for `from_samples` or a custom
crystal backend. It connects side-sharing valid pixels of the same
phase within a local misorientation threshold and skips graph cleanup.
Filtering small profiles in a measurement plan leaves their pixels in
the map and their neighbours unchanged.

The graph workflow can merge boundary artefacts, regions with invalid
convex hulls, similarly oriented neighbours and small grains, in that
order. Merging changes the segmentation and therefore the statistics.
The first passes operate within each phase. A subsequent pass handles
qualifying regions with no remaining same-phase neighbour. It can absorb
them into a neighbouring phase or exclude them if no shared side exists.
Inspect `grains.graph_result.ebsd.isolated_cleanup_records` to assess the effect on
small phases. For a hexagonal scan, check the rectangular resampling
spacing before interpreting lengths and areas.

**Controls in `kn.EBSDGraphConfig`**

| Setting | Interpretation |
| --- | --- |
| `min_phase_pixel_fraction` | Fraction of pixels needed to retain a phase. Check small phases before filtering. |
| `connectivity` | Four uses shared sides. Eight includes diagonal neighbours during segmentation and graph construction. |
| `max_misorientation_degrees` | Initial local threshold between neighbouring pixels. |
| `similar_orientation_merge_degrees` | Subsequent merge threshold for mean grain orientations. |
| `min_grain_size_pixels` | Small grains can be absorbed into their largest same-phase neighbour. |

Run the following example from the repository root to inspect how the
cleaned graph follows the grain boundaries in the 316L map.

```python
import kanapy as kn

config = kn.EBSDGraphConfig(
    min_phase_pixel_fraction=0.03,
    max_misorientation_degrees=5.0,
    min_grain_size_pixels=10,
    connectivity=4,
    similar_orientation_merge_degrees=5.0,
)
scan = kn.ebsd.read("examples/fixtures/ebsd_316L_500x500.ang")
grains = kn.ebsd.segment(scan, config=config)
result = grains.graph_result
print(result.phase_index, grains.graph.number_of_nodes())
grains.plot_graph_overlay(
    iphase=None, save_path="graph_overlay.png", show=False,
)
```

```{figure} /figs/graph_overlay.png
:width: 85%
:alt: Grain centres and neighbour connections on the 316L orientation map.

Each node represents a reconstructed grain. Edges connect neighbours.
Inspect long edges and thin regions to find questionable merges.
```

`result.graph` selects the retained phase with the largest original
pixel fraction. `result.full_graph` also includes interfaces between
phases. `result.phase_index` is the original phase ID. To draw just one
phase, pass its position in `result.ebsd.ms_data` as `iphase`.

The complete graph is also available as `grains.graph`. For a graph-only
run use `kn.ebsd.build_ebsd_graph(scan)`. Graph pixels use the original
row-column order. The calibrated `grains.labels` raster uses increasing
specimen x and y. On hexagonal maps the graph can resample at a different
pitch from the raw scan. Use the spacing on `grains.labels` for analysis.

For `report = grains.measure()`, `report.image.parent_ids[profile_id]`
gives the graph grain ID. Profiles use side connectivity. A grain connected
only across a diagonal can produce multiple profiles. Diagonal graph edges
carry no shared side length.

The graph workflow can fit grain statistics using convex hull areas
and fitted ellipses. The shared measurement workflow integrates labelled
pixel areas and spatial moments. Use the same estimator for the EBSD
map and simulated sections when comparing distributions.

## From a planar map to a volume target

A section intersects larger grains more often, and the distance between a
cut and the grain centre changes the observed profile diameter. Several
three-dimensional structures can therefore fit the same EBSD map.

* `kn.analysis.native_target` takes three-dimensional laws directly.
  Diameter and aspect ratio use lognormal parameters in the order
  `[sigma, location, scale]`. For zero location, scale is the median
  before truncation. Bounds condition the distributions.
* `kn.analysis.infer_3d` estimates parent distributions from the selected
  profiles of one phase. Its log-moment approximation assumes independent
  lognormal size and aspect distributions, an in-plane major axis, and
  ellipsoid axes proportional to $r:1:r^b$. Here $r$ is the
  aspect ratio and `depth_power` sets $b$ between zero and one.
  Check `target["provenance"]["variance_clipped"]`. A true value means
  the correction yielded a negative log-diameter variance and the model
  used zero instead. Try several plausible depths and compare virtual cuts.
* Morphological tilt is axial. Directions separated by half a turn describe
  the same major axis. The von Mises parameters are concentration and phase
  for $2\theta-\pi$ in radians. Crystal texture describes a separate
  rotation between sample and crystal frames.

### Three measured principal lengths

For paired full lengths $A \ge B \ge C > 0$, Kanapy computes the
empirical diameter $D=(ABC)^{1/3}$ and aspect $A/C$. The
grain count uses the mean ellipsoid volume $\pi E[ABC]/6$.
Packing resamples complete triplets with the intermediate axis along z
and the major and minor axes in the xy plane. The tilt law sets the
in-plane direction. The final voxel boundaries can change all three lengths.

The tet solver scales each grain's covariance axes to preserve volume.
For covariance eigenvalues $\lambda_i$, the full lengths are

$$
L_i = D \frac{\sqrt{\lambda_i}}{(\lambda_1\lambda_2\lambda_3)^{1/6}}.
$$

In addition to diameter and aspect, the solver matches each length
distribution by rank. The mean of the three half mean squared log
residuals receives the aspect weight. The default prolate penalty is
disabled for explicit triplets. This objective constrains the marginal
distributions and does not enforce a particular three-axis correlation
or assign target rows to individual grains.

## Grain-boundary morphing

By default the tetrahedral generator starts with a nearly cubic body-centred
array of sites. Its Voronoi tessellation supplies shared interfaces and
junctions. The requested count guides the search for an admissible array.
`count_tolerance` favours a cubic arrangement within the specified relative
deviation. If none qualifies, the generator falls back to a nearest count.
Check the realized count with `len(model.grain_table().ids)`.

A relative shift of the two sublattices changes the tessellation before
optimization. Subsequent node jitter and morphing preserve connectivity.
For example, increasing the number of optimization steps cannot remove an
existing four-grain line. If the junction pattern is unsuitable, inspect
another initial arrangement. Periodic cells require at least 16 requested
grains and at least two repeats per axis. The mesh represents whole grains
using translated images of boundary nodes.

### Anisotropic sites and transverse waves

For positive `anisotropy` the generator estimates preferred log pitches
from the bounded median aspect ratio $r$ and the von Mises parameters
$(\kappa,\mu)$ of the doubled angle. Let

$$
(C,S)=-\frac{I_1(\kappa)}{I_0(\kappa)}(\cos\mu,\sin\mu),\qquad
u=\mathrm{anisotropy}\,\log(\min(r,3)).
$$

The diagonal of the mean log stretch is
$u((1+C)/2,(1-C)/2,b)$ for depth exponent $b$.
Subtracting its mean gives the preferred relative log pitches.
The search compares axis permutations within the count window, preferring
complete pairs of sublattices with at most a 3:1 ratio of repeat counts.
On finite domains the default unshifted outer sites lie on the walls.
Cells are clipped to the box even if their sites move outside it.

Voronoi distances use a common positive definite metric. Coordinates
are scaled by inverse pitch, with 10% of the residual log-pitch error
applied as a correction bounded by 0.04 per axis. The normalized xy
metric entry is $-uS$ clipped to the interval [-0.35, 0.35].
These empirical limits moderate distortion of the initial cells.
The bias is global. Integer repeat counts can over-align a small array
when the target tilt law is broad.

After the sublattice shift and before tessellation, the x displacement
is $p_x[A\sin(2\pi y/L)+J\xi_x]$ with cyclic permutations for y
and z. Here $p_x$ is the pitch, $L$ is the box length,
$A$ is `center_wave`, $J$ is `center_jitter` and the
$\xi$ are independent uniform draws on [-1, 1]. All displacements
use the same input coordinates. Periodic sites wrap across box faces.
These perturbations can split four-grain lines into short triple lines.

### Fitting the distributions

For a grain of volume $V$, the equivalent sphere diameter is
$D=(6V/\pi)^{1/3}$. The ratio of major to minor axes is
$r=\sqrt{\lambda_{\max}/\lambda_{\min}}$, where the eigenvalues
come from the covariance of spatial positions within the grain.

The solver ranks diameter and aspect independently. For either positive
quantity $x$, it compares the sorted values of $N$ grains
with the target quantile function $Q$ through

$$
E_x = \frac{1}{2N}\sum_{i=1}^{N}
      \left[\log x_{(i)} -
      \log Q\left(\frac{i-1/2}{N}\right)\right]^2.
$$

Let $a \ge b \ge c$ denote the three moment-equivalent semi-axes.
The reported aspect ratio remains $a/c$. To distinguish an elongated
grain from a flattened grain, the solver can mix two losses using
$p$ (`prolate_weight`).

$$
E_{\mathrm{aspect}} = (1-p) E_{a/c} +
p \left[E_{a/b} + \frac{1}{2N}\sum_i \left(
w_b \log^2(b_i/c_i) + w_z u_{iz}^2 \right)\right].
$$

Both ratios are ranked independently against the same target quantiles.
The weights $w_b$ and $w_z$ control the transverse axes and
inclination, respectively. The major unit vector has normal component
$u_{iz}$. As the two largest eigenvalues coincide, the inclination
cost transitions smoothly to its maximum to avoid relying on an arbitrary
eigenvector. The existing tilt term still measures direction within the plane.

These are marginal losses. A good fit can coexist with a different
size–aspect correlation or a different neighbour count. The tilt term
matches the first circular moment of doubled angles and penalizes poorly
resolved principal axes. Additional terms control triangle shape, short
junction segments and bending within each grain boundary.

### Admissible movement and stopping

Each oriented face triangle and a fixed point inside its grain form a
tetrahedron. Internal triangles serve two grains with opposite orientations.
The optimizer decreases the weighted objective while protecting positive
signed tetrahedral volumes throughout each step. Fixed anchors limit how
far the geometry can change. Positive volumes alone do not guarantee
adequate element quality for a mechanical simulation.

For element volume $V_e$ and six edge lengths $l_j$, the
mean ratio $q=12(3V_e)^{2/3}/\sum_j l_j^2$ is one for a regular
tetrahedron and tends to zero for a sliver. The solver adds half the
weighted mean of $\min(0,\log(q/0.2))^2$ over all tetrahedra.
This soft penalty supplements the determinant guard. When enabled,
`min_mean_ratio` and `tets_below_01` in each history entry describe
the actual minimum and the number below 0.1. These thresholds are screening
choices. Check the exported mesh against the requirements of your solver.

**Reading a newly generated tetrahedral model's `result.status`**

| Status | Interpretation and next check |
| --- | --- |
| `stationary` | The scaled projected gradient met its tolerance. Inspect the remaining descriptor errors. |
| `max_steps` | The iteration budget was used. Review the energy trend before increasing it. |
| `geometry_limited` | Geometric constraints restricted the step. Check small elements and the initial site arrangement. |
| `stagnated` | The accepted displacement became tiny. Compare the gradient and recent losses. |
| `line_search_failed` | Backtracking ended without an acceptable step. Inspect `result.rejections`. |

For low-level controls, see `bcc_mesh` and `morph` in {doc}`kanapy`.
The high-level generator uses its own weights and geometry thresholds.
For a small nonperiodic reference, run the independent geometry audit from
the repository root.

```console
$ python examples/RVE_generation/verify_gb_morphing.py --report audit.json
```

The default fixture contains the initial mesh and ten accepted steps.
The audit checks tetrahedral geometry and compares the initial and final
descriptor losses with independent measurements. This fixture tests the
algorithm. It does not certify a different RVE.

## Grids for spectral solvers

The voxel generator samples bounded descriptors in micrometres, packs
ellipsoids and relaxes overlaps. The default anisotropic power diagram
assigns each voxel centre to a grain. For matrix or inclusion workflows
and particles with internal geometry, `Microstructure.voxelize` can
switch to the earlier growth method. Inspect packing warnings and the final
label field. Small grains can disappear on a coarse grid.

To compare solvers on the same geometry, sample an existing tet mesh on
successively finer grids. Use `kn.analysis.sampling_errors` to check the
volume change and missing labels. A separate packing run draws a new
realization even if the statistical target is identical.

## Comparing native measurements and sections

The native measurements integrate tetrahedra or cuboidal voxels in physical
coordinates. A voxel contributes its internal variance $h^2/12$ along
each direction with spacing $h$. Native interface areas use triangular
facets for tetrahedra and shared cell faces for voxels. Stair steps on an
inclined interface can inflate the grid-based area.

For planar validation, use the same physical spacing, validity mask,
minimum profile size and edge exclusion for the measured and virtual maps.
`Report.selected` marks the rows used to estimate distributions. Contacts
and two-point counts still use the valid pixels. A profile diameter
$\sqrt{4A/\pi}$ describes an area $A$ in the plane. Compare it
with another planar diameter. Use several cuts and independent realizations
to assess how sensitive the cumulative curves are to the sampled region.
