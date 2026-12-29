"""Small public facade. Backend imports are deferred until an operation needs them."""
from importlib import import_module
from pathlib import Path

from ._contracts import Domain


def generate(target, *, domain, method, options=None, seed=0):
    """Build a native RVE from a Kanapy 3D target and method-specific options.

    Both models expose the same public data attributes. Check
    ``model.result is not None`` for a morphing result and
    ``model.microstructure is not None`` for a packing run. Use
    ``model.grain_table().ids`` for distinct grain IDs on either model.

    Parameters
    ----------
    target : dict or MicrostructureParameters
        Native target dictionary or validated grain statistics.
    domain : Domain
        Simulation box with size, origin, length unit and periodicity.
    method : str
        Generator name, tet or voxel.
    options : object, optional
        Options instance for the selected generator.
    seed : int, optional
        Seed controlling the random sequence.

    Returns
    -------
    TetRVE or VoxelRVE
        Generated model with grain geometry and generation metadata.
    """
    if not isinstance(domain, Domain):
        raise TypeError('Expected a Domain')
    if method not in ('voxel', 'tet'):
        raise ValueError("Expected method='voxel' or 'tet'")
    backend = import_module('.' + method, __package__)
    return backend.generate(target, domain=domain, options=options, seed=seed)


def plot(rve, *, color_by='grain', cutaway=False, ax=None, camera=(27, 32),
         alpha=1., edge_alpha=.16, colors=None):
    """Return a Matplotlib figure and axes without showing them.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    color_by : str, optional
        Colour by grain or phase ID.
    cutaway : bool, optional
        Hide grains with centroids in the upper xyz octant.
    ax : Axes, optional
        Matplotlib axes to draw on.
    camera : tuple, optional
        Matplotlib view angles in degrees.
    alpha : float, optional
        Face opacity from zero to one.
    edge_alpha : float, optional
        Edge opacity from zero to one.
    colors : dict, optional
        Colour keyed by grain or phase ID.

    Returns
    -------
    tuple
        Matplotlib figure and axes containing the plot.

    Notes
    -----
    Adds the plotted geometry to the supplied axes and adjusts the view.
    """
    from .vis.rve import plot_rve
    return plot_rve(rve, color_by=color_by, cutaway=cutaway, ax=ax, camera=camera,
                    alpha=alpha, edge_alpha=edge_alpha, colors=colors)


def export(rve, path, *, orientations=None, **options):
    """Write VTU, MiMeDat JSON or tetrahedral Gmsh geometry or mesh data.

    JSON requires explicit time and an orientation assignment. Provide a
    sampling shape for tetrahedra. Use native solver writers for other formats.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    path : str or pathlib.Path
        Destination ending in .vtu, .json or, for TetRVE, .geo or .msh.
    orientations : OrientationAssignment, optional
        Grain orientations indexed by grain and phase ID.
    **options : object
        JSON sampling shape and time, or target edge length mesh_size for .geo.

    Returns
    -------
    Path
        Destination of the completed export.
    """
    path = Path(path)
    if path.suffix.lower() in ('.geo', '.msh'):
        from .tet import write_gmsh
        if orientations is not None:
            raise ValueError('Gmsh export does not support orientation data')
        return write_gmsh(rve, path, **options)
    if path.suffix.lower() == '.vtu':
        from .interchange.vtu import write_vtu
        return write_vtu(rve, path, orientations=orientations, **options)
    if path.suffix.lower() == '.json':
        import json
        from .interchange.mimedat import snapshots, validate
        states = snapshots(rve, orientations=orientations, **options)
        validate(states)
        path.write_text(json.dumps(states, allow_nan=False), encoding='utf-8')
        return path
    raise ValueError('Supported exports are .vtu, .json, .geo and .msh')
