# Using the first Kanapy 7 modules

Existing workflows remain supported. The updated
`Microstructure.write_data()` checks the grain orientations and phase
assignments required for MiMeDat.

## Existing and new entry points

| Existing call | New entry point | Scope |
|---|---|---|
| `kn.EBSDmap(path)` | `kn.ebsd.read(path)` then `kn.ebsd.segment(scan)` | The new path uses side-connected local misorientation thresholding. Use the existing workflow for full graph cleanup. |
| `ms.init_RVE()`, `ms.pack()`, `ms.voxelize()` | `kn.generate(target, domain=box, method="voxel", options=...)` | Single-phase bounded targets in µm. The generated adapter retains `model.microstructure` for existing solver exports. |
| `bcc_mesh(...)` then `morph(...)` | `kn.generate(target, domain=box, method="tet", options=...)` | Cubic single-phase generation. Use `kn.tet.from_morph(result, box, phases)` to retain custom solver settings. |
| `ms.generate_orientations(ebsd)` | `kn.texture.fit`, `reduce`, `assign` | Explicit pixel and volume weights with ID and phase checks. Results can differ from legacy reduction. |
| `ms.plot_voxels()` or `ms.plot_grains()` | `kn.plot(model, color_by="phase", cutaway=True)` | Returns a Matplotlib figure and axes. Call `plt.show()` for an interactive display. |
| `ms.plot_stats()` | `kn.analysis.measure(model)` | Both new models use volume moments. Historical fitted ellipsoid estimators remain available. |

Public 6.5.5 imports from `kanapy.core` remain available. For grain-boundary
morphing use `from kanapy.tet.gb_morphing import morph`. Import statistical
targets from `kanapy.analysis.grain_statistics` and the morphing loss from
`kanapy.tet.objective`.
The new namespaces import on demand. No crystallography or GUI import is
needed to measure an existing grid.

## A minimal shared workflow

Run [the 316L example](../examples/EBSD_to_RVE/kanapy_v7.py) with
`PYTHONPATH=src python examples/EBSD_to_RVE/kanapy_v7.py --output /tmp/kanapy-v7`.
The example sends one inferred target to both generators and writes native
VTU files, RVE figures and cumulative distributions. Its angles are axial
shape measurements and are independent of crystallographic rotations.

For a synthetic grid or mesh start with the following code.

```python
import kanapy as kn

box = kn.Domain.cube(50., unit="um", periodic=True)
target = kn.analysis.native_target(
    [.25, 0., 12.], [.2, 0., 1.5], [1., .3],
    diameter_bounds=(8., 19.), aspect_bounds=(1., 3.5))
model = kn.generate(target, domain=box, method="tet",
                    options=kn.tet.Options(max_steps=20), seed=101)
report = kn.analysis.measure(model)
fig, ax = kn.plot(model, cutaway=True)
kn.export(model, "model.vtu")
```

Switch to `method="voxel"` with `kn.voxel.Options(shape=(30, 30, 30))`
for packing. Inspect packing relaxation warnings or the tet solver's
`model.result.status`. Generation can finish at a step limit. Native
contact area on a voxel grid is measured along grid faces.

## Assignment, archive and export

For the single-phase 316L fixture from the repository root, use

```python
scan = kn.ebsd.read("examples/fixtures/ebsd_316L_500x500.ang")
odf = kn.texture.fit(scan.orientations)
table = model.grain_table()
support = kn.texture.reduce(odf, grains=table, seed=101)
model.orientations = kn.texture.assign(support, grains=table, seed=101)
model.save("whole.npz")                  # TetRVE only
restored = kn.tet.load("whole.npz")
kn.export(restored, "whole.json", time=0., shape=(24, 24, 24))
```

The phase IDs of the fitted map and RVE must correspond. For externally
assigned data construct `kn.OrientationAssignment(ids, phase_ids, euler, unit="rad")`.
Use Bunge triples and preserve the angle and length units in the surrounding
dataset. In-memory quaternions are scalar-first and map sample to crystal.
To colour by IPF use `rgb = kn.texture.ipf_colors(model.orientations,
symmetries=scan.orientations.symmetries)` and pass
`colors=dict(zip(model.orientations.ids, rgb))` to `kn.plot`.

JSON output is a standalone array of reference states for the
[pinned MiMeDat module](../src/kanapy/interchange/NOTICE.txt).
Both `time_point` and `time` carry the same nonnegative value. Strict JSON
export requires every grain to have a phase and an orientation. Supply
`voxel_orientations` if local rotations differ. A native voxel model defaults
to its own shape. For tetrahedra specify a grid resolution and refine if any
grain is missed. Inspect discretization with
`kn.analysis.sampling_errors(restored, restored.sample_grid((24, 24, 24)))`.
The native archive uses zero-based FE indices. The interchange grid uses
one-based xyz indices. Full mechanical metadata validation remains separate.

Use the existing dedicated Abaqus and GB writers when their solver controls
or GB-specific fields are needed. The common VTU writer adds element phase
IDs and optional Bunge angles to the native mesh.
