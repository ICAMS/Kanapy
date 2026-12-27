"""Shared display policy for labelled voxel and tetrahedral models."""
import numpy as np


def plot_rve(rve, *, color_by, cutaway, ax, camera, alpha, edge_alpha, colors):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    table = rve.grain_table()
    if color_by not in ('grain', 'phase'):
        raise ValueError("Choose color_by='grain' or 'phase'")
    values = table.ids if color_by == 'grain' else table.phase_ids
    if colors is None:
        # Keep each ID's colour fixed across subsets and representations.
        palette = plt.get_cmap('turbo')
        colors = {k: palette(.05+.9*((int(k)*.61803398875) % 1)) for k in set(values)}
    by_grain = {g: colors[v] for g, v in zip(table.ids, values)}
    keep = np.ones(len(values), bool)
    if cutaway:
        midpoint = rve.domain.origin + .5*rve.domain.size
        keep &= ~np.all(table.centroids > midpoint, axis=1)
    faces, owners = rve.surface_faces(table.ids[keep])
    if not len(faces):
        raise ValueError('No visible faces')
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': '3d'})
    polygons = Poly3DCollection(faces, facecolors=[by_grain[g] for g in owners],
                                linewidths=.35, edgecolors=(.08, .12, .17, edge_alpha))
    if alpha != 1.:
        polygons.set_alpha(alpha)
    ax.add_collection3d(polygons)
    xyz = np.asarray(faces).reshape(-1, 3)
    low = np.minimum(xyz.min(axis=0), rve.domain.origin)
    high = np.maximum(xyz.max(axis=0), rve.domain.origin+rve.domain.size)
    for i, axis in enumerate('xyz'):
        getattr(ax, f'set_{axis}lim')(low[i], high[i])
        getattr(ax, f'set_{axis}label')(f'{axis} ({rve.domain.unit})')
    ax.set_box_aspect(high-low)
    ax.view_init(*camera)
    return ax.figure, ax
