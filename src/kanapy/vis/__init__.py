# -*- coding: utf-8 -*-
"""
Top-level package for kanapy.vis module.

Install with pip install kanapy[vis]

Authors: Yousef, Rezek, Alexander Hartmaier
Institution: ICAMS, Ruhr University Bochum, Germany

 Copyright (C) 2026  by Authors, ICAMS / Ruhr University Bochum, Germany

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
See LICENSE header in repository.
"""

from importlib import import_module

__all__ = ["plot_ori", "plot_snapshots_voxel", "compare_two_snapshots_voxel"]


def __getattr__(name):
    """Load optional visualization tools on first access.

    Parameters
    ----------
    name : str
        Requested visualization symbol.

    Returns
    -------
    object
        Attribute loaded from the visualization tools module.
    """
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".vis_tools", __name__), name)
