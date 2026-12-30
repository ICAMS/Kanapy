# Kanapy 7

Kanapy builds synthetic polycrystalline representative volume elements (RVEs)
from statistical targets or electron backscatter diffraction (EBSD) maps.
Choose a discretization for your solver, inspect the grain boundaries, then
compare the reconstructed and measured microstructures.

* **Finite elements.** Start with a conforming tetrahedral mesh for
  polyhedral grains arranged in a regular pattern. The
  grain-boundary solver moves shared nodes to fit grain statistics.
* **Spectral solvers.** Generate a labelled voxel grid by packing and
  voxelization, or sample an existing tetrahedral RVE on a regular grid.
* **Validation.** Use the same physical measurements for both models.
  Compare an EBSD map with virtual sections taken in the measured plane.

Start with {doc}`readme` for installation. {doc}`applications` helps you
choose a workflow. {doc}`usage` shows how to generate, plot and measure RVEs.

```{toctree}
:maxdepth: 2

readme
applications
usage
method
kanapy
contributing
authors
history
outdated/index
```

## Indices

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
