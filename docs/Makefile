# Build the MyST Markdown manual with Sphinx. From the repository root,
# install the documentation dependencies with python -m pip install -e ".[docs]".
PYTHON      ?= python
SPHINXBUILD ?= $(PYTHON) -m sphinx
SPHINXOPTS  ?=
SOURCEDIR   = .
BUILDDIR    ?= builds
CHECKDIR    ?= _build

.PHONY: help check

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
	@echo "  check       build the Markdown manual in $(CHECKDIR)/html with warnings as errors"

# Validate all sources without replacing the published HTML.
check:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(CHECKDIR)" -E -W --keep-going $(SPHINXOPTS) $(O)

# Keep the standard Sphinx targets, including html, clean and latexpdf.
%:
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
