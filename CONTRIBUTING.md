# Contributing

Contributions are welcome, and they are greatly appreciated! Every
little bit helps, and credit will always be given.

You can contribute in many ways:

## Types of Contributions

### Report Bugs

Report bugs at <https://github.com/ICAMS/Kanapy/issues>.

If you are reporting a bug, please include:

-   Your operating system name and version.
-   Any details about your local setup that might be helpful in
    troubleshooting.
-   Detailed steps to reproduce the bug.

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with \"bug\"
and \"help wanted\" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with
\"enhancement\" and \"help wanted\" is open to whoever wants to
implement it.

### Write Documentation

Kanapy could always use more documentation, whether as part of the
official kanapy docs, in docstrings, or even on the web in blog posts,
articles, and alike.

### Submit Feedback

The best way to send feedback is to file an issue at
<https://github.com/ICAMS/Kanapy/issues>.

If you are proposing a feature:

-   Explain in detail how it would work.
-   Keep the scope as narrow as possible, to make it easier to
    implement.

## Get Started!

Ready to contribute? Here\'s how to set up [kanapy]{.title-ref} for
local development.

::: note
::: title
Note
:::

For a complete tutorial on forking, see
<https://help.github.com/en/articles/fork-a-repo>
:::

1.  Fork the [kanapy]{.title-ref} repo on GitHub.
2.  Clone your fork locally:

``` console
$ git clone git@github.com:your_name_here/kanapy.git
```

3.  Create a development environment with Python 3.14. Kanapy 7 supports
    Python 3.10 through 3.15. Keep changes compatible with Python 3.10.

```console
$ cd kanapy
$ git switch dev
$ conda env create -f environment.yml -n knpy-dev
$ conda activate knpy-dev
$ python -m pip install -e ".[dev,gmsh]"
```

Gmsh is optional. Use `.[dev]` to omit the Gmsh SDK and its integration tests.

4.  Create a topic branch for local development.

```console
$ git switch -c name-of-your-bugfix-or-feature
```

5.  Run the tests after making changes.

```console
$ python -m pytest tests/ -v
```

6.  Commit your changes and push your branch to GitHub:

``` console
(knpy-dev) $ git add .
(knpy-dev) $ git commit -m "Your detailed description of your changes."
(knpy-dev) $ git push origin name-of-your-bugfix-or-feature
```

7.  Submit a pull request through the GitHub website.

## Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1.  The pull request should include tests.
2.  If the pull request adds functionality, the docs should be updated.
    Put your new functionality into a function with a docstring, and add
    the feature to the list in README.md.
3.  Check the GitHub Actions results for all supported Python versions
    from 3.10 through 3.15 before merging.

::: note
::: title
Note
:::

For more on pull requests, see
<https://help.github.com/en/articles/about-pull-requests>
:::

## Tips

To run a subset of tests:

``` console
(knpy) $ py.test tests.test_entities
```
