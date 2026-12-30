(v7-api)=

# Code reference

Use {doc}`usage` for a first reconstruction and {doc}`applications` for
worked examples. The signatures below are generated from the source tree.
Examples use `import kanapy as kn`. An RVE has one physical domain and one
grain table. Join data by grain ID, since the ID need not be the row number.

```{contents} On this page
:local:
:depth: 1
```

## Generation, plotting and export

```{py:module} kanapy
```

```{eval-rst}
.. autofunction:: generate

.. autofunction:: plot
```

Supply a Matplotlib 3D axes as `ax` to arrange matching views in a
figure. The camera angles are elevation and azimuth in degrees. For
`color_by='grain'` or `'phase'`, key the `colors` mapping by the
corresponding IDs. A cutaway hides grains whose centroids lie above
the box midpoint in all three coordinates. It preserves whole grains.

```{eval-rst}
.. autofunction:: export
```

For format-specific keyword arguments see {func}`kanapy.tet.write_gmsh`,
{func}`kanapy.interchange.vtu.write_vtu`
and {func}`kanapy.interchange.mimedat.snapshots`.

```{eval-rst}
.. autoclass:: Domain
   :members:
   :undoc-members:

.. autoclass:: GrainTable

.. autoclass:: Contacts

.. autoclass:: OrientationAssignment
   :members:
   :undoc-members:

.. autoclass:: OrientationField

.. autoclass:: LabelMap2D
```

## Tetrahedral RVEs

```{py:module} kanapy.tet
```

```{eval-rst}
.. autoclass:: Options
```

A missing `n_grains` selects a count using the target and box size.
The solver chooses a feasible lattice near this count. Check
`len(model.grain_table().ids)` for the realised number.
`phase_id` labels the single phase. For the other lattice controls,
see {func}`kanapy.tet.gb_morphing.bcc_mesh`.

```{eval-rst}
.. autofunction:: generate

.. autoclass:: TetRVE
   :members:
   :undoc-members:

.. autofunction:: load

.. autofunction:: from_morph

.. autofunction:: refine

.. autofunction:: write_gmsh

.. autofunction:: read_gmsh
```

## Surface construction and optimisation

```{py:module} kanapy.tet.gb_morphing
```

Use this interface to set solver controls beyond {class}`kanapy.tet.Options`.
The high-level generator uses statistical weights `(1., 1., .05)`,
`bending=.2`, `shape=.6`, `min_det_ratio=.08` and
`tet_quality_weight=4.`. See {doc}`usage` for the automatic prolate weight.
The low-level function retains the earlier defaults, with both the
prolate and tetrahedral penalties disabled. Pass the original anchors with the
final mesh to reconstruct the same tetrahedra.

```{eval-rst}
.. autofunction:: bcc_mesh

.. autofunction:: randomize_sizes

.. autofunction:: morph
```

The three statistical weights multiply the diameter, aspect ratio
and axial tilt losses, in that order. `max_backtracks` bounds the
number of step reductions. Inspect the returned history and status
before accepting a mesh.

```{eval-rst}
.. autoclass:: MorphResult

.. autofunction:: star_tets

.. autofunction:: save_replay
```

A replay contains the initial mesh and each accepted state.
A saved {meth}`kanapy.tet.TetRVE.save` model contains the final
mesh and cannot substitute for a replay.

To check the nonperiodic 16-grain reference from the repository root, run

```console
$ python examples/RVE_generation/verify_gb_morphing.py --report audit.json
```

The verifier checks 11 states against geometric constraints and compares
the initial and final descriptor losses with an independent calculation
from tetrahedra. For a custom nonperiodic trajectory, supply the matching
target JSON to enable that comparison.

```console
$ python examples/RVE_generation/verify_gb_morphing.py replay.npz --target target.json --report custom.json
```

```{eval-rst}
.. autofunction:: kanapy.tet.surface_quality.diagnose_surface

.. autofunction:: kanapy.tet.surface_quality.junction_statistics

.. autofunction:: kanapy.tet.surface_quality.section_neighborhoods

.. autofunction:: kanapy.tet.surface_quality.periodic_neighborhoods
```

## Mesh and solver files

Pass the complete tetrahedral model to preserve refined connectivity and
grain orientations. The surface writer also accepts the original
`model.result.mesh` with `anchors=model.result.anchors`.

```{eval-rst}
.. autofunction:: kanapy.tet.write_abaqus

.. autofunction:: kanapy.tet.gb_paraview.write_vtu

.. autofunction:: kanapy.interchange.vtu.write_vtu

.. autofunction:: kanapy.interchange.mimedat.snapshots

.. autofunction:: kanapy.interchange.mimedat.validate
```

## Voxel RVEs

```{py:module} kanapy.voxel
```

```{eval-rst}
.. autoclass:: Options

.. autofunction:: generate

.. autoclass:: VoxelRVE
   :members:
   :undoc-members:
```

## EBSD geometry and crystallographic texture

```{py:module} kanapy.ebsd
```

```{eval-rst}
.. autofunction:: read

.. autofunction:: from_samples

.. autofunction:: segment

.. autofunction:: build_ebsd_graph

.. autoclass:: Scan
   :members:

.. autoclass:: Reconstruction
   :members:
   :undoc-members:
```

```{py:module} kanapy.texture
```

```{eval-rst}
.. autofunction:: random

.. autofunction:: unimodal

.. autofunction:: multimodal

.. autofunction:: plot_comparison

.. autoclass:: SyntheticODF
   :members:

.. autofunction:: fit

.. autofunction:: reduce

.. autofunction:: assign

.. autofunction:: ipf_colors

.. autoclass:: PhaseODF
   :members:

.. autoclass:: ReducedTexture
```

## Target laws, measurements and comparisons

```{py:module} kanapy.analysis
```

```{eval-rst}
.. autoclass:: MicrostructureParameters
   :members:

.. autoclass:: LogNormal

.. autoclass:: AxialTilt
   :members: from_mean_angle, mean_angle
```

The public shortcut `kn.analysis.native_target` calls the function
documented below. The adjacent helpers for section correction and grain
count estimation live in the `grain_statistics` submodule.

```{py:module} kanapy.analysis.grain_statistics
```

```{eval-rst}
.. autofunction:: native_target

.. autofunction:: ebsd_target

.. autofunction:: estimate_count
```

```{currentmodule} kanapy.analysis
```

```{eval-rst}
.. autofunction:: infer_3d

.. autoclass:: Plan2D
   :members:
   :undoc-members:

.. autofunction:: measure

.. autoclass:: Report

.. autofunction:: sections

.. autofunction:: two_point

.. autoclass:: Correlations

.. autofunction:: compare

.. autofunction:: plot_comparison

.. autofunction:: sampling_errors
```

## Established microstructure workflows

```{currentmodule} kanapy
```

The class interface remains available for existing packing, voxelisation,
multiphase and solver workflows. Its plotting methods operate on the
microstructure's internal data. Use {func}`kanapy.plot` for native
`TetRVE` and `VoxelRVE` models.

```{eval-rst}
.. autoclass:: Microstructure
   :members:
   :undoc-members:

.. autofunction:: set_stats

.. autofunction:: import_stats

.. autofunction:: import_voxels

.. autoclass:: EBSDmap
   :members:

.. autofunction:: write_stats

.. autofunction:: pickle2microstructure

.. autoclass:: EBSDGraphConfig

.. autoclass:: EBSDGraphOutputOptions

.. autoclass:: EBSDGraphResult

.. autofunction:: build_ebsd_graph

.. autofunction:: load_ebsd_graph

.. autofunction:: load_graph_result

.. autofunction:: write_graph_result_outputs
```
