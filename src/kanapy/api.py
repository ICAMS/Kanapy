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
    """
    if not isinstance(domain, Domain):
        raise TypeError('Expected a Domain')
    if method not in ('voxel', 'tet'):
        raise ValueError("Expected method='voxel' or 'tet'")
    backend = import_module('.' + method, __package__)
    return backend.generate(target, domain=domain, options=options, seed=seed)


def plot(rve, *, color_by='grain', cutaway=False, ax=None, camera=(27, 32),
         alpha=1., edge_alpha=.16, colors=None):
    """Return a Matplotlib figure and axes without showing them."""
    from .vis.rve import plot_rve
    return plot_rve(rve, color_by=color_by, cutaway=cutaway, ax=ax, camera=camera,
                    alpha=alpha, edge_alpha=edge_alpha, colors=colors)


def export(rve, path, *, orientations=None, **options):
    """Write .vtu or a validated .json MiMeDat snapshot array.

    JSON requires explicit time and an orientation assignment. Provide a
    sampling shape for tetrahedra. Use native solver writers for other formats.
    """
    path = Path(path)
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
    raise ValueError('Supported common exports are .vtu and .json')
