# -*- coding: utf-8 -*-

"""
Top-level package for kanapy.core module with core utilities.
defines all user interfaces: API, CLI and GUI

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

from importlib import import_module
from importlib.util import find_spec

_modules = {
    "api": ("Microstructure",),
    "initializations": ("set_stats",),
    "plotting": ("plot_voxels_3D", "plot_polygons_3D", "plot_mean_ellipsoids_from_stats"),
    "input_output": ("export2abaqus", "writeAbaqusMat", "pickle2microstructure",
                     "import_voxels", "import_stats", "write_stats"),
    "rve_stats": ("find_rot_axis", "bbox", "get_grain_geom"),
    "cli": ("start",),
}
_exports = {name: "." + module for module, names in _modules.items() for name in names}
# The optional private module lives beside core in the package root.
triple_surf = find_spec("..triple_surface", __package__) is not None
if triple_surf:
    _exports["create_ref_ell"] = "..triple_surface"
__all__ = [*_exports, "triple_surf"]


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
    if name not in _exports:
        raise AttributeError(name)
    value = getattr(import_module(_exports[name], __package__), name)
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
