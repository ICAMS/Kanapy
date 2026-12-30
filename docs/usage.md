(usage)=

# Usage

Build a periodic representative volume element (RVE) with conforming
tetrahedra, inspect its grain boundaries and prepare a finite element
calculation. For a spectral solver, sample that same geometry on a grid or
generate a separate voxel RVE by packing ellipsoids.

Run the Python blocks in order with Kanapy 7 installed. They write to
`rve-results` in the current directory. For a measured target, see
{doc}`applications`. The {ref}`v7-api` covers the full call signatures.

## Specify a three-dimensional target

Start with a single phase in a periodic cube of edge length 40 µm.
Each lognormal law takes the log standard deviation, location and scale.
For example, the untruncated diameter law has median 12 µm. The bounds
restrict its support to 8–19 µm. The last pair gives the von Mises
concentration and centre in radians for the doubled axial angle
$2\theta-\pi$. This angle describes the projected long axis of a
grain. Crystal orientations enter separately in {doc}`applications`.

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import kanapy as kn

out = Path("rve-results")
out.mkdir(exist_ok=True)
box = kn.Domain.cube(40., unit="um", periodic=True)
parameters = kn.analysis.MicrostructureParameters(
    dimension=3,
    equivalent_diameter=kn.analysis.LogNormal(log_std=.25, location=0., scale=12.),
    aspect_ratio=kn.analysis.LogNormal(log_std=.2, location=0., scale=1.5),
    tilt_angle=kn.analysis.AxialTilt(concentration=1., phase=.3),
    diameter_bounds=(8., 19.), aspect_bounds=(1., 3.5))
target = kn.analysis.native_target(parameters)
tet = kn.generate(target, domain=box, method="tet", seed=101,
                  options=kn.tet.Options(max_steps=20, size_variance=.0016))
history = tet.result.history
print(tet.result.status, len(history) - 1, "accepted steps")
print(history[0]["energy"], history[-1]["energy"])
```

The generator starts with a body-centred cubic (BCC) arrangement and
moves boundary nodes while preserving connectivity. Check the actual
number of grains, the stopping condition and the change in energy.
`max_steps` signals an exhausted iteration budget. A run can also stop
when the geometry prevents a safe update. Compare the resulting
distributions with your targets before using the mesh in a simulation.

**Controls for `kn.tet.Options`**

| Option | Default | Effect |
| --- | --- | --- |
| `n_grains` | `None` | Infer a count from the volume and size law, or request a count. Periodic BCC needs at least 16 grains. |
| `count_tolerance` | `0.05` | Prefer a nearly cubic array within 5% of the requested count. Fall back to the nearest feasible count. |
| `max_steps` | `60` | Limit the morphing iterations. Increase this if energy is still decreasing and the fitted distributions need improvement. |
| `anisotropy` | `0.` | Set the strength of the target aspect and tilt bias from 0 to 1. Positive values change the lattice search and finite wall inset. |
| `center_wave` | `0.` | Displace sites transversely by one sine period across the box. Try 0.05 for a peak displacement of 5% of each axis pitch. |
| `center_jitter` | `0.` | Add uniform random site offsets up to this fraction of each pitch. Supply a seed. Keep both amplitudes nonnegative and their sum below 0.25. |
| `size_variance` | `0.` | Set the initial variance of log diameter changes relative to the reference mesh. Here 0.0016 gives 0.04 log standard deviation. |
| `sublattice_offset` | `(0, 0, 0)` | Shift the two lattices oppositely by fractions of their pitches. Keep each component below 0.25 in absolute value. |
| `phase_id` | `0` | Set the single phase identifier. Match it to the texture data. |
| `shape` | `0.6` | Penalize poorly shaped surface triangles. This controls mesh quality independently of grain elongation. |
| `min_det_ratio` | `0.08` | Keep every tetrahedron above this fraction of its initial signed volume. Use a value strictly between zero and one. |
| `tet_quality_weight` | `4.0` | Penalize tetrahedral mean ratios below 0.2. Zero disables the penalty. |
| `prolate_weight` | `None` | Mix the conventional and prolate fits. Automatic selection uses 0.3 for native targets and zero-depth-exponent EBSD targets, zero for other inferred targets. |
| `minor_axis_weight` | `0.5` | Within the prolate fit, favour equal intermediate and shortest axes. |
| `out_of_plane_weight` | `0.5` | Within the prolate fit, favour major axes in the xy plane. |

For the full prolate model use `prolate_weight=1.`. For a target with
no preferred plane set `out_of_plane_weight=0.`. To reproduce the earlier
generation settings use `shape=1., min_det_ratio=.15, prolate_weight=0.,
tet_quality_weight=0.` in `kn.tet.Options`. The voxel generator is unchanged.

## Inspect the mesh and grain statistics

```python
stats = kn.analysis.measure(tet)
print(len(stats.ids), "grains,", len(tet.tets), "tetrahedra")
print("Total volume (µm³)", stats.measures.sum())
print("Median aspect ratio", np.median(stats.aspect))
print("Mean neighbours", stats.degrees.mean())
np.testing.assert_allclose(stats.measures.sum(), np.prod(box.size))
```

Each row describes one physical grain. The aspect ratio is
$\sqrt{\lambda_{\max}/\lambda_{\min}}$ for the eigenvalues of
the spatial covariance matrix. Neighbour counts use distinct
grain IDs, even when two grains touch across several periodic images.
This example produced 54 grains and 3,888 tetrahedra with a total volume
of 64,000 µm³.

```python
fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "3d"},
                         figsize=(10, 5), layout="constrained")
kn.plot(tet, ax=axes[0], edge_alpha=.08)
axes[0].set_title("Whole grains")
kn.plot(tet, ax=axes[1], cutaway=True, edge_alpha=.35)
axes[1].set_title("Cutaway with element edges")
fig.savefig(out / "tet-views.png", dpi=160)
plt.show()
```

```{figure} /figs/tet-views.png
:alt: Two views of periodic grains, showing exposed triangular facets in the cutaway.

Whole periodic grains can extend beyond the repeat box. The right view
removes entire grains to reveal internal interfaces. Drag either view
in an interactive Matplotlib window to rotate it.
```

**Common options for `kn.plot`**

| Option | What to inspect |
| --- | --- |
| `cutaway=True` | Hide grains whose centroids exceed the box midpoint along all three axes. For an exact grid layer, use the section example below. |
| `color_by="grain"` | Identify grains. Choose `"phase"` for a phase map. Pass `colors` as a mapping from every model ID to a colour. |
| `camera=(27, 32)` | Set elevation and azimuth in degrees. Use the same view to compare runs. |
| `edge_alpha`, `alpha` | Adjust edge opacity and overall opacity in the range 0–1. |
| `ax` | Draw on an existing Matplotlib 3D axis for side-by-side views. |

## Check the triangular grain boundaries

Before exporting the mesh, examine the lower tail of the triangle
angle distribution. The threshold is a screening choice. It cannot
certify tetrahedral quality for an analysis.

```python
from kanapy.tet.surface_quality import diagnose_surface

final = tet.result.history[-1]
print("Minimum tet mean ratio", final["min_mean_ratio"])
print("Tets below 0.1", final["tets_below_01"])
quality = diagnose_surface(tet.result.mesh, min_angle=15.)
print(quality.summary()["triangle_min_angle_degrees"])
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.hist(quality.triangle_min_angles, bins=np.arange(0, 61, 2),
        color="#167776", edgecolor="white")
ax.axvline(15., color="#ae402c", linestyle="--", label="15° threshold")
ax.set(xlabel="Smallest angle per triangle (degrees)", ylabel="Triangle count")
ax.legend()
fig.savefig(out / "angles.png", dpi=160)
plt.show()
```

```{figure} /figs/angles.png
:alt: Histogram of minimum triangle angles with a screening threshold of 15 degrees.

The smallest angle was 12.22° and the fifth percentile was 19.99°.
Use the surface VTU below to locate narrow facets.
```

## Prepare a finite element model

```python
from kanapy.tet.gb_paraview import write_vtu

kn.export(tet, out / "tet.vtu")
tet.save(out / "tet.npz")
restored = kn.tet.load(out / "tet.npz")
write_vtu(tet.result.mesh, out / "interfaces.vtu", surface=True)
kn.tet.write_abaqus(restored, out / "elastic.inp",
                    macro_gradient=np.diag([.001, 0., 0.]))
```

Open `tet.vtu` in ParaView and colour cells by `GrainID`. Overlay
`interfaces.vtu` with edges visible to locate narrow triangular faces.
The NPZ archive stores tetrahedra, the periodic node map and any assigned
grain orientations. The interface plot uses the live `tet.result`
because the archive omits the optimization trajectory.

The Abaqus/Standard deck uses four-node tetrahedra, grain sets and a
single isotropic example material. The prescribed displacement gradient
sets the axial strain to 0.001 and constrains transverse strain. Periodic
equations couple translated copies to master nodes. Review material
parameters, units, boundary conditions and element quality for the
intended calculation.

## Refine grain interiors with Gmsh

Install the optional Gmsh Python package in the environment running
Kanapy with `python -m pip install gmsh`. When installing Kanapy from
the source checkout, use `python -m pip install ".[gmsh]"` to include it.

```python
refined = kn.tet.refine(tet, mesh_size=2.0)
print(len(tet.tets), len(refined.tets))
kn.tet.write_abaqus(refined, out / "refined.inp")
```

{func}`kanapy.tet.refine` takes a generated or reloaded
{class}`kanapy.tet.TetRVE` and returns a new model with the same grain
IDs, phases and assigned crystal orientations. It rebuilds periodic node
correspondence for the refined mesh. Kanapy builds the geometry and
retrieves the tetrahedra directly through the Gmsh Python SDK in memory.
No intermediate files or shell commands are needed. The original model
remains available for comparison.

If you already initialized Gmsh, Kanapy creates a temporary model,
restores your previous model selection and resets the options it changed.
Other session settings can still affect meshing. Avoid concurrent calls
to the Gmsh SDK while refinement is running.

The target edge length is in domain units, here micrometres. It applies
to grain interiors and interfaces. The default is one quarter of the
cube root of the mean grain volume. Remeshing can also coarsen an already
fine mesh. Inspect element quality before a solve.

### Run Gmsh separately

To keep intermediate files or run Gmsh on another machine, use the
following workflow. Export and import work without the Gmsh Python package.

```python
geo = kn.export(tet, out / "grains.geo", mesh_size=2.0)
```

Run the following command from the directory containing `rve-results`.

```shell
gmsh -3 rve-results/grains.geo -o rve-results/fine.msh
```

The geometry uses the domain length unit, here micrometres. Each grain
has a physical volume tag equal to its ID and a name such as
`Grain_12_Phase_0`. Neighbouring volumes share one surface per interface
triangle. Gmsh may subdivide triangles while retaining their planes and
edges. The original interior anchor nodes are discarded. Short edges
can still force small elements, so inspect element quality before a solve.

| Option | Effect |
| --- | --- |
| `mesh_size` | Target edge length for geometry export. Defaults to one quarter of the cube root of the mean grain volume. Decrease it for finer elements both inside grains and on their boundaries. |
| `.geo` | Rebuild the volume mesh from closed grain shells. For periodic models, translated surfaces receive matching meshes. Keep the resulting MSH 4.1 periodic node map for solver constraint generation. |
| `.msh` | Save the current four-node tetrahedra directly in ASCII MSH 2.2. This preserves connectivity and grain tags and omits periodic coupling. |

For uniform subdivision of an existing nonperiodic mesh, use
`kn.export(model, "coarse.msh")` and run
`gmsh coarse.msh -refine -o subdivided.msh`. One pass divides each
tetrahedron into eight. See the
[Gmsh reference manual](https://gmsh.info/doc/texinfo/gmsh.html)
for meshing and periodicity options.

### Import the refined mesh and write Abaqus input

Save the original model **after** assigning grain orientations. Gmsh
stores the grain and phase IDs in the physical volume groups. The
original model supplies the Bunge angles, angle unit and domain.

```python
source = kn.tet.load(out / "tet.npz")
fine = kn.tet.read_gmsh(out / "fine.msh", source=source)
print(len(source.tets), len(fine.tets))
print("Periodic copies", np.count_nonzero(fine.shifts.any(axis=1)))
fine.save(out / "fine.npz")
kn.export(fine, out / "fine.vtu")
kn.tet.write_abaqus(fine, out / "fine.inp")
```

The reader accepts linear tetrahedra in ASCII MSH 4.1 or 4.2 and
nonperiodic ASCII MSH 2.2. It checks the source grain IDs, phase mapping,
volumes and centroids. With no source archive, supply `domain=box` and
an optional `orientations=assignment` keyed by grain ID. A periodic
model requires saved periodic links. The reader combines intersecting
seams into one master per node class and checks that seam triangles match.

The Abaqus writer uses the imported connectivity and creates three
displacement equations per periodic copy. For assigned orientations it
defines a local crystal frame for each grain with
[*ORIENTATION](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-orientation.htm)
and references it in the grain's solid section. Replace the isotropic
example material to model orientation-dependent behaviour.

(spectral-grid)=

## Prepare a regular grid for a spectral solver

**Keep the morphed grains.** Sample grain IDs at cell centres. This is
useful when comparing a spectral calculation and a finite element
calculation on the same physical grains.

```python
shape = (32, 32, 32)
grid = tet.sample_grid(shape)
error = kn.analysis.sampling_errors(tet, grid)
print("Missing grains", error["lost_ids"])
print("Largest volume error (µm³)", np.max(np.abs(error["residual"])))
```

Increase the resolution if any grain disappears or if volume errors
are too large. For this example the 32³ grid retained all grains, but
the largest absolute volume change was about 46 µm³.

**Generate a separate voxel RVE.** Use the same bounded target in µm.
The voxel generator packs ellipsoids and assigns grid cells to grains.
The grain count and identities may differ from the tetrahedral example.

```python
voxel = kn.generate(target, domain=box, method="voxel", seed=101,
                    options=kn.voxel.Options(shape=shape, relaxation_steps=500))
print(voxel.spacing, voxel.labels.shape)
kn.export(voxel, out / "voxel.vtu")
fig, ax = kn.plot(voxel, cutaway=True, edge_alpha=.05)
fig.savefig(out / "voxel.png", dpi=160)
plt.show()
```

**Controls for `kn.voxel.Options`**

| Option | Default | Effect |
| --- | --- | --- |
| `shape` | `(60, 60, 60)` | Set the cell counts in x, y and z. Here 32 cells per side give a spacing of 1.25 µm. |
| `relaxation_steps` | `500` | Limit final overlap relaxation. Zero disables it. |

Check `voxel.microstructure.simbox.packing_relaxation` for the stop reason
and remaining contacts. In this example relaxation reached the step limit
with overlaps. The grid still assigns a single grain ID to each cell.
Check the grain statistics before accepting the packing.

Both generators return the same public data attributes. Test for a value
with `is not None` instead of `hasattr`. A reloaded tet archive has no
live morphing result, and a voxel grid constructed from labels has no
packing run. Use the grain table for distinct IDs because `tet.grain_ids`
contains one entry per element while `voxel.grain_ids` lists unique IDs.

```python
for model in (tet, voxel):
    print(len(model.grain_table().ids), "grains")
    if model.result is not None:
        print("Morphing", model.result.status)
    if model.microstructure is not None:
        packing = model.microstructure.simbox.packing_relaxation
        print("Packing converged", packing["converged"])
```

```python
fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
for ax, labels, name in zip(axes, (grid, voxel.labels),
                            ("Sampled tetrahedra", "Packed voxels")):
    image = labels[:, :, shape[2] // 2].T
    ax.imshow(image, origin="lower", interpolation="nearest",
              extent=(0, 40, 0, 40), cmap="turbo")
    ax.set(title=name, xlabel="x (µm)", ylabel="y (µm)")
fig.savefig(out / "sections.png", dpi=160)
plt.show()
```

```{figure} /figs/sections.png
:alt: Two grain ID maps on the same square grid at the same height.

The same grid layer through two independently constructed RVEs.
Colours label grains within each panel. The transpose places x on
the horizontal axis and y on the vertical axis.
```

For a solver-specific input file, preserve the xyz indexing, physical
spacing and the mapping from grain IDs to phases and orientations.
`voxel.labels` and `grid` contain grain IDs. Use
`kn.analysis.measure(voxel)` for the same volume and neighbourhood
statistics used above. Contact areas on this grid follow voxel faces,
so compare their sensitivity to the spacing.

## Compare a generated RVE with its target

Use `kn.analysis.plot_comparison(model, target)` for either generator.
This compares the native three-dimensional grains with the requested
distributions. For comparison with an EBSD map, use virtual sections as
in {doc}`applications`.

The following independent example uses a narrow distribution of elongated
grains. It overlays both methods and measures junctions on the tet mesh.

```python
import kanapy as kn
import matplotlib.pyplot as plt
import numpy as np
from kanapy.tet.surface_quality import junction_statistics

target = kn.analysis.native_target(
    [.7, 0., 15.], [.1, 0., 5.], [.1, 1.5],
    diameter_bounds=(2., 8.), aspect_bounds=(3., 7.))
box = kn.Domain.cube(20., unit="um", periodic=False)
models = {}
for name, options in [
    ("Tet", kn.tet.Options(max_steps=60, count_tolerance=.05,
                           sublattice_offset=(.1, .1, 0.))),
    ("Voxel", kn.voxel.Options(shape=(30, 30, 30))),
]:
    model = kn.generate(target, domain=box, method=name.lower(),
                        seed=23, options=options)
    models[name] = model
    aspect = kn.analysis.measure(model).aspect
    print(name, len(aspect), np.median(aspect),
          np.mean((aspect >= 3.) & (aspect <= 7.)))
    if model.result is not None:
        print(junction_statistics(model.result.mesh))

fig, axes = kn.analysis.plot_comparison(models, target)
plt.show()
```

```{figure} /figs/aspect-comparison.png
:alt: Grain diameter, aspect ratio and tilt distributions showing a shortfall in tet elongation.

The dashed curves represent the target laws after applying the bounds.
Each grain carries equal weight. Undefined projected axes are excluded
from the tilt curve. The bounds constrain the target, so individual
reconstructed grains can fall outside them.
```

The target median aspect ratio is about 5. This run gave medians of 2.87
for 66 tet grains and 4.48 for 70 voxel grains. The voxel packing reached
its relaxation limit with residual overlaps. The tet run stopped at the
iteration limit. Inspect both diagnostics before using either model.

With these settings, the estimated count of 67 selects a 66-site lattice.
Its 24 four-grain segments persist through morphing. Changing only
`count_tolerance` to 0.08 admits a 72-site lattice with no four-grain
segments in this case. Its median aspect ratio was still only 2.79.
Check junctions and shape distributions independently.

### Target-driven initialization

For the elongated example above, try a wider count window to give the
generator more freedom to match the weak tilt preference.

```python
options = kn.tet.Options(anisotropy=1., center_wave=.05, center_jitter=.01,
                         count_tolerance=.08, sublattice_offset=(.1, .1, 0.))
model = kn.generate(target, domain=box, method="tet", seed=23, options=options)
for step in (model.result.history[0], model.result.history[-1]):
    print(step["min_mean_ratio"], step["tets_below_01"], step["moment_error"])
```

With seed 23 the 72-grain mesh had no four-grain segments, a final
median aspect ratio of 2.86 and an axial moment error of 0.16.
Tightening the window to 5% produced 64 grains and improved the median
to 3.12, but increased the axial moment error to 0.98. Compare both
descriptors before selecting a lattice.

For periodic models start with zero sublattice offset. Large offsets
combined with small waves can create slivers. The initializer warns
when a new option is active and a tetrahedron has mean ratio below 0.1.
This is a screening threshold. Check the optimized mesh separately.
The history fields for tetrahedral quality require a positive
`tet_quality_weight`, as used by default.

Run `examples/RVE_generation/study_tet_initialization.py` to print
initial and final diagnostics as CSV. Use `--figure sections.png` to
compare finite 316L sections or `--sweep` to vary the amplitudes
without morphing.

## Planar inputs and three principal lengths

The parameter object accepts named laws or the usual parameter sequences.
Pass it directly to `kn.generate` and `kn.analysis.plot_comparison`, or
use `parameters.to_target()` to obtain a JSON-compatible dictionary.
The original three-array form of `native_target` remains available.

```python
P = kn.analysis.MicrostructureParameters
tilt = kn.analysis.AxialTilt.from_mean_angle(
    mean_angle=np.deg2rad(30.), concentration=1.5)
planar = P(dimension=2, equivalent_diameter=(.6, 0., 12.),
           aspect_ratio=(.2, 0., 2.), tilt_angle=tilt,
           diameter_bounds=(3., 25.), aspect_bounds=(1., 4.),
           depth_power=0.)
print(planar.equivalent_diameter_3d, planar.aspect_ratio_3d)
```

The two input laws describe number-weighted **profiles**. They require
zero location. The same stereological correction as for EBSD reports
estimates the 3D laws before truncation. The depth exponent varies from
0 for a prolate assumption to 1 for an oblate assumption. Both cutoffs
apply to the 3D laws. Use a nonnegative diameter lower bound and an
aspect lower bound of at least one. Supply finite upper limits.

The constructor names missing inputs and rejects invalid intervals or
unsupported point masses. A lower-to-upper ratio above 0.75 triggers a
warning, as does a retained probability below 0.01%. Narrow distributions
can be intentional. The voxel generator uses direct sampling for narrow
intervals, point masses and nonzero depth exponents.

For measured 3D data, pass **full principal lengths** in µm, one row per
grain across the three arrays. The samples supply their own support.
Equal transverse lengths describe prolate grains and equal long lengths
describe oblate grains.

```python
axes = P(major_axis=[16., 14., 12.],
         intermediate_axis=[10., 14., 6.],
         minor_axis=[6., 5., 6.], tilt_angle=tilt)
model_axes = kn.generate(axes, domain=box, method="tet", seed=101,
                         options=kn.tet.Options(max_steps=20))
fig, _ = kn.analysis.plot_comparison(model_axes, axes)
```

When only three marginal laws are available, the following constructor
pairs corresponding quantiles. This assumes perfect rank correlation
for continuous laws. Use measured triplets when their dependence matters.

```python
laws = P.from_axis_distributions(
    major_axis=(.2, 0., 16.), intermediate_axis=(.2, 0., 10.),
    minor_axis=(.2, 0., 6.), tilt_angle=tilt,
    axis_bounds=((8., 24.), (5., 15.), (3., 9.)), samples=1024)
```
