# Contributing

## Report a reproducible problem

Open a [Kanapy issue](https://github.com/ICAMS/Kanapy/issues) with the
Python and Kanapy versions, the operating system, a short script, the expected
result and the observed behaviour. For a generation problem, include the
target, box size and units, periodicity, options, random seed and solver
status. Use a synthetic input if the original map cannot be shared.

## Test a change

Start a topic branch from `dev` and follow {doc}`readme` to activate
a Python 3.14 development environment. Maintain compatibility with
Python 3.10. GitHub Actions runs the test suite on each Python minor
version from 3.10 through 3.15 for pushes and pull requests targeting
`dev` or `master`. To include the optional Gmsh tests locally, run

```console
$ python -m pip install -e ".[dev,gmsh]"
$ python -m pytest -q tests
```

Without Gmsh, install `.[dev]` and the SDK tests will be skipped.
For a focused check, select the relevant directory in `tests`, such as
`tests/tet`, `tests/voxel`, `tests/analysis`, `tests/ebsd` or
`tests/texture`. Include the relevant top-level test files as well.
Changes to shared interfaces should also exercise `tests/contracts`
and `tests/integration`.

## Build the manual

Edit the MyST Markdown sources under `docs`. Check the examples against
the source checkout and build into a temporary directory to leave published
files untouched.

```console
$ python -m pip install -e ".[docs]"
$ make -C docs check
```

Open `docs/_build/html/index.html` and check the figures, option tables
and links. In your pull request, summarize the user-visible change, any
compatibility impact and the tests you ran.

Use `make -C docs html` to rebuild the site under `docs/builds/html`.
The site entry point at `docs/index.html` redirects there. For a build
without Make, run `python -m sphinx -W --keep-going -b html docs docs/_build/html`.

Use Markdown headings, pipe tables and fenced code examples. In
`kanapy.md`, keep the autodoc commands inside MyST `eval-rst` fences
so Sphinx can parse the generated Python signatures and docstrings.
