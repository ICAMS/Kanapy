# Getting started

## Installation

Kanapy 7 supports Python 3.10 through 3.15. Python 3.10 remains the minimum for existing workflows. On Python 3.15 some scientific dependencies may require compilation, depending on your platform.

Install a published release from [conda-forge](https://conda-forge.org) with `conda install conda-forge::kanapy` or from [PyPI](https://pypi.org/project/kanapy/) with `python -m pip install kanapy`. Older releases may have different Python requirements.

## Development version

Kanapy 7 supports Python 3.10 through 3.15. **Use Python 3.14 for new
development environments.** The supplied Conda environment selects
Python 3.14, NumPy below 2.6 and Numba 0.68 or newer for orix. From
the root of the checkout, create an environment separate from any
existing `knpy` installation.

```console
$ conda env create -f environment.yml -n knpy-dev
$ conda activate knpy-dev
$ python -m pip install -e ".[dev]"
```

To use another supported interpreter, including Python 3.10, start
with that interpreter as `python` and create a virtual environment.
On Python 3.15, packages such as h5py, scikit-image and PyCifRW may
need local builds if wheels are unavailable for your platform.

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ python -m pip install --upgrade pip
$ python -m pip install -e ".[dev]"
$ python -c "import kanapy as kn; print(kn.__version__)"
```

On Windows, activate the environment with
`.venv\Scripts\Activate.ps1` in PowerShell instead of the `source`
command. The version check should print a 7.x version. Select the same
Python environment as your notebook kernel.

## Inspect a first mesh

This example fits a small, single-phase aggregate in a cube with a side
length of 10 µm. A cutaway exposes internal grains. Keep the plot open to
rotate the sample in an interactive Matplotlib backend.

```python
import kanapy as kn
import matplotlib.pyplot as plt

target = kn.analysis.native_target(
    [0.25, 0, 4.5], [0.2, 0, 1.35], [1.0, 0.3],
    diameter_bounds=(2.0, 8.0), aspect_bounds=(1.0, 3.0),
)
box = kn.Domain.cube(10.0, unit="um", periodic=False)
model = kn.generate(
    target, domain=box, method="tet", seed=23,
    options=kn.tet.Options(n_grains=16, max_steps=10),
)
report = kn.analysis.measure(model)
print(len(report.ids), model.result.status, report.measures.sum())
fig, ax = kn.plot(model, cutaway=True)
plt.show()
```

Check that the grain volumes sum to 1,000 µm³. This checks volume balance.
The distribution fit and element quality need separate checks. See
{doc}`usage` for larger examples and {doc}`method` for interpreting the
statistics. The {doc}`kanapy` section lists function arguments and defaults.

## Choose an entry point

| Task | Kanapy 7 entry point | Scope |
| --- | --- | --- |
| Reconstruct EBSD profiles | `kn.ebsd.read` and `kn.ebsd.segment` | Side-connected segmentation. `kn.EBSDmap` retains the established graph workflow. |
| Generate a mesh | `kn.generate(..., method="tet")` | Single-phase cubes with finite or periodic boundaries. |
| Generate a grid | `kn.generate(..., method="voxel")` | Single-phase packing with finite diameter and aspect bounds in a domain measured in µm. |
| Fit and assign texture | `kn.texture.fit`, `reduce` and `assign` | Join crystallographic orientations to grains by ID and phase. |
| Inspect and measure | `kn.plot` and `kn.analysis.measure` | Common plotting options and physical moments for both discretizations. |
| Exchange data | `kn.export` | VTU for inspection or a MiMeDat JSON snapshot with phase, orientation and time information. |

Existing scripts can keep using `kn.Microstructure`, `init_RVE()`,
`pack()` and `voxelize()`. Use this interface for multiphase packing.
For a grid generated through `kn.generate`, the original instance is
available as `model.microstructure`. The updated `write_data()` validates
phase and orientation assignments before MiMeDat export.

## Citation and licensing

Please cite the [Kanapy software paper](https://doi.org/10.21105/joss.01732)
and record the version used. The software is licensed under the
[GNU AGPL v3](https://www.gnu.org/licenses/agpl-3.0.html). The documentation
text and artwork are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See {doc}`authors` for
the contributors and {doc}`history` for changes between versions.
