"""
Top-level package for kanapy with default ORIX backend

use pip install kanapy-mtex for version based on MTEX library, depending on Matlab

 Copyright (C) 2025, 2026  by {__author__} ICAMS / Ruhr University Bochum, Germany

 This program is free software: you can redistribute it and/or modify
 it under the terms of the GNU Affero General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.

 This program is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU Affero General Public License for more details.

 You should have received a copy of the GNU Affero General Public License
 along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import logging
from importlib.metadata import version as distribution_version
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    import tomli as tomllib


def _get_version() -> str:
    """
    Read the version of the loaded source tree or installed distribution.

    The public package attribute and command line interface share this value.

    Returns
    -------
    str
        Version from the source project or installed package metadata.
    """
    pyproject = Path(__file__).resolve().parents[2] / 'pyproject.toml'
    if pyproject.is_file():
        with pyproject.open('rb') as file:
            return tomllib.load(file)['project']['version']
    return distribution_version('kanapy')

__version__ = _get_version()

from importlib import import_module
from .core import triple_surf

logger = logging.getLogger(__name__)
poly_scale = 1.6
__author__ = ('Mahesh R.G Prasad, Abhishek Biswas, Golsa Tolooei Eshlaghi, Ronak Shoghi, '
              'Napat Vajragupta, Yousef Rezek, Hrushikesh Uday Bhimavarapu, Alexander Hartmaier')
__email__ = 'alexander.hartmaier@rub.de'
__backend__ = "orix"
__all__ = ["Microstructure", "set_stats", "pickle2microstructure", "import_voxels",
           "import_stats", "write_stats", "start", "EBSDmap", "ODF",  "createOriset",
           "createOrisetRandom", "get_ipf_colors", "plot_pole_figure",
           "plot_pole_figure_proj", "plot_voxels_3D", "plot_polygons_3D", "plot_mean_ellipsoids_from_stats",
           "triple_surf", "EBSDGraphConfig", "EBSDGraphOutputOptions",
           "EBSDGraphResult", "build_ebsd_graph", "load_ebsd_graph", "load_graph_result",
           "write_graph_result_outputs"]

if triple_surf:
    __all__.append("create_ref_ell")

MTEX_AVAIL = False  # legacy flag for downwards compatibility

# Preserve the 6.x facade without importing plotting, GUI or orix at startup.
_exports = {name: "core" for name in __all__}
_exports.update(dict.fromkeys(("EBSDmap", "ODF", "createOriset", "createOrisetRandom",
                               "get_ipf_colors", "plot_pole_figure", "plot_pole_figure_proj"),
                              "texture"))
_exports.update(dict.fromkeys(("EBSDGraphConfig", "EBSDGraphOutputOptions",
                               "EBSDGraphResult", "build_ebsd_graph", "load_ebsd_graph",
                               "load_graph_result", "write_graph_result_outputs"),
                              "graph_workflow"))
_records = ("Domain", "GrainTable", "Contacts", "OrientationAssignment", "OrientationField", "LabelMap2D", "RVE")
_actions = ("generate", "plot", "export")
_namespaces = ("voxel", "tet", "analysis", "texture", "ebsd", "interchange")
_exports.update(dict.fromkeys(_records, "_contracts"))
_exports.update(dict.fromkeys(_actions, "api"))
__all__ += [*_records, *_actions, *_namespaces]


def __getattr__(name):
    """Resolve and cache a public package attribute.

    Parameters
    ----------
    name : str
        Public symbol to resolve lazily.

    Returns
    -------
    object
        Imported module or exported symbol.

    Notes
    -----
    Caches the imported object in the module namespace.
    """
    if name in _namespaces:
        return import_module("." + name, __name__)
    if name not in _exports:
        raise AttributeError(name)
    value = getattr(import_module("." + _exports[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    """List the names available for interactive discovery.

    Returns
    -------
    list
        Sorted names of module globals and public exports.
    """
    return sorted(set(globals()).union(__all__))
