# -*- coding: utf-8 -*-
"""
Subroutines for plotting of microstructures

Created on Mon Oct  4 07:52:55 2021

@author: Alexander Hartmaier, Golsa Tolooei Eshlaghi, Ronak Shoghi, Yousef Rezek
"""

import logging
from contextlib import contextmanager
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import lognorm
from pathlib import Path
from typing import Any, Dict, Tuple, Optional, Mapping



#from PyQt5.QtWidgets import QApplication

#def dpi_system():
#    """
#    A function to get the working system's DPI
#    """
#    app = QApplication(sys.argv)
#    screen = app.screens()[0]
#    dpi = screen.physicalDotsPerInch()
#    app.quit()
#    return dpi

#def plot_dpi():
#    """
#    Calculates the scaled DPI value for matplotlib
#    """
#    system_dpi = 200 #dpi_system()
#    dpi_scale = 100/system_dpi
#    matplotlib_dpi = 100 * dpi_scale
#    return matplotlib_dpi


@contextmanager
def capture_figures(output_dir, stage, paths, show=False):
    """
    Save and close figures created by one plotting stage.

    The scoped display hook lets plotting routines call ``plt.show`` while
    recording each new figure before an optional preview.

    Parameters
    ----------
    output_dir : pathlib.Path or str
        Directory for saved PNG images.
    stage : str
        Descriptive filename prefix.
    paths : list of pathlib.Path
        Files written during this run, extended as figures are saved.
    show : bool, optional
        Display saved figures interactively before closing them.

    Yields
    ------
    None
        Execute the plotting stage inside the context.

    Notes
    -----
    The temporary ``plt.show`` hook is scoped to this context and is not
    suitable for concurrent plotting stages.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_show = plt.show
    existing = set(plt.get_fignums())
    counter = 0

    def save_and_show(*args, **kwargs):
        """
        Save new figures before handing control to an optional preview.

        Parameters
        ----------
        *args, **kwargs : object
            Display arguments from plotting routines.

        Returns
        -------
        None
            Saves and closes the figures, advances the image counter and appends the output
            paths.
        """
        nonlocal counter
        figures = [plt.figure(number) for number in plt.get_fignums() if number not in existing]
        try:
            for figure in figures:
                counter += 1
                path = output_dir / f"{stage}_{counter:02d}.png"
                figure.savefig(path, dpi=160, bbox_inches="tight")
                paths.append(path)
            if show and figures:
                previous_show(block=True)
        finally:
            for figure in figures:
                plt.close(figure)

    plt.show = save_and_show
    try:
        yield
        save_and_show()
    finally:
        plt.show = previous_show
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def plot_voxels_3D(
    data: np.ndarray,
    Ngr: Optional[int] = None,
    sliced: bool = False,
    dual_phase: Optional[bool] = None,
    mask: Optional[np.ndarray] = None,
    cmap: str = 'prism',
    alpha: float = 1.0,
    silent: bool = False,
    clist: Any = None,
    asp_arr: Any = None,
    phases: bool = False,
    cols: Optional[list[str]] = None) -> Optional[Any]:
    """
    Plot voxels in microstructure, each grain with a different color. Sliced
    indicates whether one eighth of the box should be removed to see internal
    structure. With alpha, the transparency of the grains can be adjusted.

    Parameters
    ----------
    data : int array
        Grain number or phase number associated to each voxel
    Ngr : int, optional
        Number of grains. The default is 1.
    sliced : Boolean, optional
        Indicate if one eighth of box is invisible. The default is False.
    dual_phase : Boolean, optional
        Indicate if microstructure is dual phase. The default is False.
    mask : bool array, optional
        Mask for voxels to be displayed. The default is None, in which case
        all voxels will be plotted (except sliced).
    cmap : color map, optional
        Color map for voxels. The default is 'prism'.
    alpha : float, optional
        Adjust transparency of voxels in alpha channel of color map.
        The default is 1.0.
    clist : (Ngr, 3)-ndarray
        List of RGB colors for each grain
    silent : bool, optional
        Suppress interactive display and return the figure.
    asp_arr : array_like, optional
        Display aspect ratios along the three axes.
    phases : bool, optional
        Interpret voxel labels as phase IDs.
    cols : list, optional
        Colours used for the material phases.

    Returns
    -------
    Figure or None
        Figure when silent is true. Otherwise the plot is shown.
    """
    if dual_phase is not None:
        print('Use of "dual_phase" is depracted. Use parameter "phases" instead.')
        phases = dual_phase
    if Ngr is not None:
        print('Use of "Ngr" is depracted. Value will be determined automatically.')
    if cols is None:
        cols = ['red', 'green', 'lightblue', 'orange', 'gray']
    Nx = data.shape[0]
    Ny = data.shape[1]
    Nz = data.shape[2]
    if asp_arr is None:
        asp_arr = [1, 1, 1]
    if mask is None:
        vox_b = np.full(data.shape, True, dtype=bool)
    else:
        vox_b = mask
    if phases:
        Ngr = len(np.unique(data))
    else:
        Ngr = np.max(data)
        if np.min(data) == 0:
            Ngr += 1
    if clist is None:
        cm = plt.get_cmap(cmap, Ngr)
        colors = cm(data.astype(int))
    else:
        colors = np.ones((Nx, Ny, Nz, 4))
        grl = np.unique(data)
        if grl[0] == 0:
            grl = grl[1:]
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    igr = data[i, j, k]
                    if igr > 0:
                        ind = np.where(grl == igr)[0]
                        colors[i, j, k, 0:3] = clist[ind[0]]
                    else:
                        colors[i, j, k, 0:3] = [0.3, 0.3, 0.3]

    if sliced:
        ix = int(Nx / 2)
        iy = int(Ny / 2)
        iz = int(Nz / 2)
        vox_b[ix:Nx, iy:Ny, iz:Nz] = False

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    colors[:, :, :, -1] = alpha  # add semi-transparency
    ax.voxels(vox_b, facecolors=colors, edgecolors=colors, shade=True)
    ax.set(xlabel='x', ylabel='y', zlabel='z')
    ax.set_title('Voxelated microstructure')
    ax.view_init(30, 30)
    ax.set_xlim(right=Nx)
    ax.set_ylim(top=Ny)
    ax.set_zlim(top=Nz)
    ax.set_box_aspect(asp_arr)
    if silent:
        return fig
    else:
        plt.show(block=True)

def plot_polygons_3D(
    geometry: Mapping[str, Any],
    cmap: str = 'prism',
    alpha: float = 0.4,
    ec: Any = None,
    dual_phase: Optional[bool] = None,
    silent: bool = False,
    asp_arr: Any = None,
    phases: bool = False,
    cols: Optional[list[str]] = None) -> Optional[Any]:
    """
    Plot triangularized convex hulls of grains based on vertices and simplices

    Parameters
    ----------
    geometry : dict
        Dictionary containing grain geometry with keys:
        - 'Grains': dict with simplices (triangles) for each grain
        - 'Points': ndarray of vertex coordinates (N, 3)
    cmap : str, optional
        Colormap for coloring the triangles. Default is 'prism'.
    alpha : float, optional
        Transparency of the polygons. Default is 0.4.
    ec : color or list, optional
        Edge color for triangles. Default is [0.5, 0.5, 0.5, 0.1].
    dual_phase : bool, optional
        Deprecated. Use `phases` instead. If True, grains are colored
        by phase in red/green contrast.
    silent : bool, optional
        If True, returns the figure object instead of showing it. Default is False.
    asp_arr : list of 3 floats, optional
        Aspect ratio for the 3D axes (x, y, z). Default is [1, 1, 1].
    phases : bool, optional
        If True, colors grains according to their phase number.
    cols : list of str, optional
        Colors to use for each phase when `phases=True`.

    Returns
    -------
    fig : matplotlib.figure.Figure, optional
        Matplotlib figure object if `silent=True`.

    Notes
    -----
    - The `dual_phase` parameter is deprecated. Use `phases` to control
      coloring by phase.
    - Each grain is plotted using its convex hull triangles defined in
      `geometry['Grains'][igr]['Simplices']`. APD geometry uses shared Surface
      triangles once, colored by the first adjacent grain or its phase.
    """
    if dual_phase is not None:
        print('Use of "dual_phase" is depracted. Use parameter "phases" instead.')
        phases = dual_phase
    if cols is None:
        cols = ['red', 'green', 'lightblue', 'orange', 'gray']
    if ec is None:
        ec = [0.5, 0.5, 0.5, 0.1]
    if asp_arr is None:
        asp_arr = [1, 1, 1]
    grains = geometry['Grains']
    pts = geometry['Points']
    Ng = np.amax(list(grains.keys()))
    cm = plt.get_cmap(cmap, Ng)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    for igr in grains.keys():
        if geometry.get('Representation') in ('APD', 'PeriodicWholeGrains'):
            surface = geometry['Surface']
            triangles = surface.triangles[[i for i, pair in enumerate(surface.face_grains)
                                           if pair[0] == igr]]
        else:
            triangles = grains[igr]['Simplices']
        if len(triangles) == 0:
            continue
        if phases:
            icol = grains[igr]['Phase']
            if icol < len(cols):
                col = cols[icol]
            else:
                col = 'gray'
        else:
            col = list(cm(igr))
            col[-1] = alpha  # change alpha channel to create semi-transparency
        ax.plot_trisurf(pts[:, 0], pts[:, 1], pts[:, 2],
                        triangles=triangles, color=col,
                        edgecolor=ec, linewidth=1)
    ax.set(xlabel='x', ylabel='y', zlabel='z')
    ax.set_title('Polygonized microstructure')
    ax.view_init(30, 30)
    ax.set_box_aspect(asp_arr)
    if silent:
        return fig
    else:
        plt.show(block=True)

def plot_ellipsoids_3D(
    particles: list[Any],
    cmap: str = 'prism',
    dual_phase: Optional[bool] = None,
    silent: bool = False,
    asp_arr: Any = None,
    phases: bool = False,
    cols: Optional[list[str]] = None) -> Optional[Any]:
    """
    Display ellipsoids after the packing procedure

    Parameters
    ----------
    particles : list
        List of ellipsoid objects representing particles in the microstructure.
    cmap : str, optional
        Color map for ellipsoids. Default is 'prism'.
    dual_phase : bool, optional
        Deprecated. Use `phases` instead. If True, ellipsoids are colored
        according to phase (red/green contrast).
    silent : bool, optional
        If True, returns the figure object without displaying it. Default is False.
    asp_arr : list of 3 floats, optional
        Aspect ratio for the 3D axes (x, y, z). Default is [1, 1, 1].
    phases : bool, optional
        If True, ellipsoids are colored according to their phase number.
    cols : list of str, optional
        List of colors used for each phase when `phases=True`.

    Returns
    -------
    fig : matplotlib.figure.Figure, optional
        The matplotlib figure object if `silent=True`.

    Notes
    -----
    - The `dual_phase` parameter is deprecated. Use `phases` to control
      coloring by phase.
    - Each ellipsoid is represented by its surface mesh generated via
      `surfacePointsGen` method of the ellipsoid object.
    """
    if asp_arr is None:
        asp_arr = [1, 1, 1]
    if dual_phase is not None:
        print('Use of "dual_phase" is depracted. Use parameter "phases" instead.')
        phases = dual_phase
    if cols is None:
        cols = ['red', 'green', 'lightblue', 'orange', 'gray']
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set(xlabel='x', ylabel='y', zlabel='z')
    ax.view_init(30, 30)
    Npa = len(particles)
    cm = plt.get_cmap(cmap, Npa+1) if not phases else None

    for i, pa in enumerate(particles):
        if pa.duplicate:
            continue
        if phases:
            icol = pa.phasenum
            if icol < len(cols):
                color = cols[icol]
            else:
                color = 'gray'
        else:
            color = cm(i + 1)
        pts = pa.surfacePointsGen(nang=100)
        ctr = pa.get_pos()
        x = (pts[:, 0] + ctr[0]).reshape((100, 100))
        y = (pts[:, 1] + ctr[1]).reshape((100, 100))
        z = (pts[:, 2] + ctr[2]).reshape((100, 100))
        ax.plot_surface(x, y, z, rstride=4, cstride=4, color=color, linewidth=0, antialiased=False)
    ax.set_box_aspect(asp_arr)
    if silent:
        return fig
    else:
        plt.show(block=True)

def plot_particles_3D(
    particles: list[Any],
    cmap: str = 'prism',
    dual_phase: bool = False,
    plot_hull: bool = True,
    silent: bool = False,
    asp_arr: Any = None) -> Optional[Any]:
    """
    Display inner polyhedra and optional hulls of ellipsoids after packing procedure

    Parameters
    ----------
    particles : list
        List of ellipsoid objects containing inner polygons and convex hulls.
    cmap : str, optional
        Colormap for ellipsoids. Default is 'prism'.
    dual_phase : bool, optional
        If True, colors ellipsoids according to phase (red/green contrast).
    plot_hull : bool, optional
        If True, plots the outer hull of the ellipsoid. Default is True.
    silent : bool, optional
        If True, returns the figure object instead of displaying the plot.
    asp_arr : list of 3 floats, optional
        Aspect ratio for the 3D axes (x, y, z). Default is [1, 1, 1].

    Returns
    -------
    fig : matplotlib.figure.Figure, optional
        Matplotlib figure object if `silent=True`.

    Notes
    -----
    - Each ellipsoid must have an inner polygon (`pa.inner`) to be plotted.
    - The convex hull of the ellipsoid is displayed using `plot_trisurf`.
    - If `plot_hull` is True, the outer surface of the ellipsoid is also plotted
      using `plot_surface`.
    """
    if asp_arr is None:
        asp_arr = [1, 1, 1]
    fig = plt.figure(figsize=plt.figaspect(1))
    ax = fig.add_subplot(111, projection='3d')
    ax.set(xlabel='x', ylabel='y', zlabel='z')
    ax.view_init(30, 30)

    Npa = len(particles)
    cm = plt.get_cmap(cmap, Npa)

    for i, pa in enumerate(particles):
        if pa.duplicate is not None:
            continue
        if pa.inner is None:
            logging.error(f'Ellipsoid {pa.id} without inner polygon cannot be plotted.')
            continue
        if dual_phase:
            if pa.phasenum == 0:
                col = 'red'
            elif pa.phasenum == 1:
                col = 'green'
            else:
                col = 'lightblue'
        else:
            col = cm(i + 1)  # set to 'b' for only blue ellipsoids
        pa.sync_poly()
        pts = pa.inner.points
        ax.plot_trisurf(pts[:, 0], pts[:, 1], pts[:, 2],
                        triangles=pa.inner.convex_hull, color=col,
                        edgecolor='k', linewidth=1)
        if plot_hull:
            col = [0.7, 0.7, 0.7, 0.3]
            pts = pa.surfacePointsGen(nang=100)
            ctr = pa.get_pos()
            x = (pts[:, 0] + ctr[None, 0]).reshape((100, 100))
            y = (pts[:, 1] + ctr[None, 1]).reshape((100, 100))
            z = (pts[:, 2] + ctr[None, 2]).reshape((100, 100))
            ax.plot_surface(x, y, z, rstride=4, cstride=4, color=col, linewidth=0)
    ax.set_box_aspect(asp_arr)
    if silent:
        return fig
    else:
        plt.show(block=True)

def plot_output_stats(data_list, labels, iphase=None,
                      gs_data=None, gs_param=None,
                      ar_data=None, ar_param=None,
                      save_files=False, silent=False, enhanced_plot=False):
    """
    Evaluate and plot particle- and RVE grain statistics, including equivalent diameters and aspect ratios

    Parameters
    ----------
    data_list : list of dict
        List of dictionaries containing particle/grain statistics. Each dictionary
        should include keys like 'eqd', 'eqd_scale', 'eqd_sig', 'ar', 'ar_scale', 'ar_sig'.
    labels : list of str
        Labels indicating the type of data in `data_list`, e.g., ['Grains', 'Partcls'].
    iphase : int, optional
        Phase index to label the plots. Default is None.
    gs_data : array-like, optional
        Experimental equivalent diameter data for comparison. Default is None.
    gs_param : tuple, optional
        Parameters for lognormal distribution of experimental data (s, loc, scale). Default is None.
    ar_data : array-like, optional
        Experimental aspect ratio data for comparison. Default is None.
    ar_param : tuple, optional
        Parameters for lognormal distribution of experimental aspect ratio data (s, loc, scale). Default is None.
    save_files : bool, optional
        If True, saves the generated figures as PNG files. Default is False.
    silent : bool, optional
        If True, returns the figure objects instead of showing them. Default is False.
    enhanced_plot : bool, optional
        If True, produces higher-resolution comparison plots using lognormal PDFs. Default is False.

    Returns
    -------
    fig : matplotlib.figure.Figure, optional
        Figure object if `silent=True`.

    Notes
    -----
    - The function can compare statistical distributions between grains, particles, and experimental data.
    - Both histograms and lognormal probability density functions are used to display distributions.
    - If `enhanced_plot=True`, PDFs for equivalent diameter and aspect ratio are plotted using a dense x-axis.
    - `labels` must contain at least 'Grains' or 'Voxels'. Otherwise, a ValueError is raised.
    """
    if 'Grains' not in labels and 'Voxels' not in labels:
        print(f'Argument "labels": {labels}')
        raise ValueError('Either grains or voxels must be provided in labaels for statistical analysis.')
    if 'Grains' in labels:
        # if grain information is given plot this for comparison
        ind = labels.index('Grains')
    else:
        # otherwise use voxel statistics
        ind = labels.index('Voxels')
    # process equiv. diameter data
    grain_eqDia = data_list[ind]['eqd']
    data = [grain_eqDia]
    label = [labels[ind]]
    mu_gr = data_list[ind]['eqd_scale']
    std_gr = data_list[ind]['eqd_sig']
    grain_lognorm = lognorm(std_gr, scale=mu_gr)
    # process aspect ratio data
    grain_AR = data_list[ind]['ar']
    sig_ar = data_list[ind]['ar_sig']
    sc_ar = data_list[ind]['ar_scale']
    ar_lognorm = lognorm(sig_ar, scale=sc_ar)

    if 'Partcls' in labels:
        ind = labels.index('Partcls')
        par_eqDia = data_list[ind]['eqd']
        data.append(par_eqDia)
        label.append('Particles')

        total_eqDia = np.concatenate(data)
        mu_par = data_list[ind]['eqd_scale']
        std_par = data_list[ind]['eqd_sig']
        par_lognorm = lognorm(s=std_par, scale=mu_par)
        par_AR = data_list[ind]['ar']
        particles = True
    else:
        par_eqDia = None
        total_eqDia = data[0]
        particles = False
    if gs_data is not None:
        data.append(gs_data)
        label.append('Experiment')
        total_eqDia = np.concatenate([total_eqDia, gs_data])
    if enhanced_plot:
        # Determine x-axis limits for equivalent diameter
        dia_cutoff_min = np.min(total_eqDia)
        dia_cutoff_max = np.max(total_eqDia)
        x_lim_dia = dia_cutoff_max # * 1.5

        # Plot the equivalent diameter PDF
        sns.set(color_codes=True)
        fig, ax = plt.subplots(2, 1, figsize=(8, 8))
        xaxis_dia = np.linspace(dia_cutoff_min, x_lim_dia, 1000)

        # plot lognormal distribution of stats parameters
        if gs_param is not None:
            y = lognorm.pdf(xaxis_dia, gs_param[0], loc=gs_param[1], scale=gs_param[2])
            """area = np.trapz(y, xaxis_dia)
            if np.isclose(area, 0.):
                logging.debug(f'Expt. AREA interval: {np.min(xaxis_dia)}, {np.max(xaxis_dia)}')
                logging.debug(np.amin(grain_eqDia))
                logging.debug(np.amax(grain_eqDia))
                area = 1.
            y /= area"""
            ax[0].plot(xaxis_dia, y, linestyle='-', linewidth=3.0, label='Input')
            ax[0].fill_between(xaxis_dia, 0, y, alpha=0.3)

        # Plot PDF for equivalent diameter
        ypdf2 = grain_lognorm.pdf(xaxis_dia)
        """area = np.trapz(ypdf2, xaxis_dia)
        if np.isclose(area, 0.):
            logging.debug(f'Grain AREA interval: {area}')
            logging.debug(np.amin(xaxis_dia))
            logging.debug(np.amax(xaxis_dia))
            area = 1.
        ypdf2 /= area"""
        ax[0].plot(xaxis_dia, ypdf2, linestyle='-', linewidth=3.0, label='Output')
        ax[0].fill_between(xaxis_dia, 0, ypdf2, alpha=0.3)

        ax[0].legend(loc="upper right", fontsize=12)
        ax[0].set_xlabel('Equivalent diameter (μm)', fontsize=16)
        ax[0].set_ylabel('Density', fontsize=16)
        ax[0].tick_params(labelsize=12)
        ax[0].set_xlim(left=dia_cutoff_min*0.9, right=x_lim_dia*1.1)
        if iphase is not None:
            ax[0].set_title(f'Equivalent Diameter Distribution - Phase {iphase}', fontsize=20)

        # Determine x-axis limits for aspect ratio
        ar_cutoff_min = np.min(grain_AR)
        ar_cutoff_max = np.max(grain_AR)
        if particles:
            ar_cutoff_min = min(ar_cutoff_min, np.min(par_AR))
            ar_cutoff_max = max(ar_cutoff_max, np.max(par_AR))
        x_lim_ar = ar_cutoff_max  # * 1.5
        xaxis_ar = np.linspace(ar_cutoff_min, x_lim_ar, 1000)

        # plot lognormal distribution for aspect ratio parameters
        if ar_param is not None:
            y = lognorm.pdf(xaxis_ar, ar_param[0], loc=ar_param[1], scale=ar_param[2])
            """area = np.trapz(y, xaxis_ar)
            y /= area"""
            ax[1].plot(xaxis_ar, y, linestyle='-', linewidth=3.0, label='Input')
            ax[1].fill_between(xaxis_ar, 0, y, alpha=0.3)
        # Plot the PDF for aspect ratio
        ypdf2 = ar_lognorm.pdf(xaxis_ar)
        """area = np.trapz(ypdf2, xaxis_ar)
        if np.isclose(area, 0.0):
            logging.debug('Small area for aspect ratio of grains.')
            logging.debug(ypdf2, xaxis_ar)
            area = 1.0
        ypdf2 /= area"""
        ax[1].plot(xaxis_ar, ypdf2, linestyle='-', linewidth=3.0, label='Output')
        ax[1].fill_between(xaxis_ar, 0, ypdf2, alpha=0.3)

        ax[1].legend(loc="upper right", fontsize=12)
        ax[1].set_xlabel('Aspect ratio', fontsize=16)
        ax[1].set_ylabel('Density', fontsize=16)
        ax[1].tick_params(labelsize=12)
        ax[1].set_xlim(left=ar_cutoff_min*0.9, right=x_lim_ar*1.1)
        if iphase is not None:
            ax[1].set_title(f'Aspect Ratio Distribution - Phase {iphase}', fontsize=20)

        if save_files:
            fname = 'equiv_diameter_and_aspect_ratio_comp.png'
            plt.savefig(fname, bbox_inches="tight")
            print(f"'{fname}' is placed in the current working directory\n")

        if silent:
            return fig
        else:
            plt.show(block=True)
    else:

        # NOTE: 'fd' produces better estimates for non-normal datasets
        shared_bins = np.histogram_bin_edges(total_eqDia, bins='fd')
        binNum = len(shared_bins)

        # Plot the histogram & PDF for equivalent diameter
        sns.set(color_codes=True)
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))

        # Plot histogram
        ax[0].hist(data, density=True, bins=binNum, label=label)
        ax[0].legend(loc="upper right", fontsize=12)
        ax[0].set_xlabel('equivalent diameter (μm)', fontsize=14)
        ax[0].set_ylabel('frequency', fontsize=12)
        ax[0].tick_params(labelsize=12)
        if iphase is not None:
            ax[0].set_title(f'Phase {iphase}')

        # Plot PDF
        ypdf2 = grain_lognorm.pdf(grain_eqDia)
        """area = np.trapz(ypdf2, grain_eqDia)
        if np.isclose(area, 0.):
            logging.debug(f'Grain AREA interval: {area}')
            logging.debug(np.amin(grain_eqDia))
            logging.debug(np.amax(grain_eqDia))
            area = 1.
        ypdf2 /= area"""
        ax[1].plot(grain_eqDia, ypdf2, linestyle='-', linewidth=3.0, label=label[0])
        ax[1].fill_between(grain_eqDia, 0, ypdf2, alpha=0.3)
        if particles:
            #par_lognorm = lognorm(std_par, scale=mu_par)
            ypdf1 = par_lognorm.pdf(par_eqDia)
            """area = np.trapz(ypdf1, par_eqDia)
            if np.isclose(area, 0.):
                logging.debug(f'Particle AREA interval: {area}')
                logging.debug(np.amin(par_eqDia))
                logging.debug(np.amax(par_eqDia))
                area = 1.
            ypdf1 /= area"""
            ax[1].plot(par_eqDia, ypdf1, linestyle='-', linewidth=3.0, label='Particles')
            ax[1].fill_between(par_eqDia, 0, ypdf1, alpha=0.3)
        if gs_param is not None:
            x0 = np.min(grain_eqDia)
            x1 = np.max(grain_eqDia)
            if particles:
                x0 = min(np.min(par_eqDia), x0)
                x1 = max(np.max(par_eqDia), x1)
            x = np.linspace(x0, x1, num=50)
            y = lognorm.pdf(x, gs_param[0], loc=gs_param[1], scale=gs_param[2])
            """area = np.trapz(y, x)
            if np.isclose(area, 0.):
                logging.debug(f'Expt. AREA interval: {x0}, {x1}')
                logging.debug(np.amin(grain_eqDia))
                logging.debug(np.amax(grain_eqDia))
                area = 1.
            y /= area"""
            ax[1].plot(x, y, '--k', label='Experiment')

        ax[1].legend(loc="upper right", fontsize=16)
        ax[1].set_xlabel('equivalent diameter (μm)', fontsize=18)
        ax[1].set_ylabel('density', fontsize=18)
        ax[1].tick_params(labelsize=14)
        if iphase is not None:
            ax[1].set_title(f'Phase {iphase}')
        if save_files:
            fname = 'equiv_diameter_comp.png'
            plt.savefig(fname, bbox_inches="tight")
            print(f"    '{fname}' is placed in the current working directory\n")
        plt.show()

        # Plot the aspect ratio comparison
        if particles:
            ind = labels.index('Partcls')
            par_AR = data_list[ind]['ar']
            # Concatenate corresponding arrays to compute shared bins
            total_AR = np.concatenate([grain_AR, par_AR])
            sig_par = data_list[ind]['ar_sig']
            sc_par = data_list[ind]['ar_scale']
            par_lognorm = lognorm(sig_par, scale=sc_par)
            data = [grain_AR, par_AR]
        else:
            total_AR = grain_AR
            data = [grain_AR]
        if ar_data is not None:
            data.append(ar_data)
            label.append('Experiment')
        # Find the corresponding shared bin edges
        shared_AR = np.histogram_bin_edges(total_AR, bins='fd')

        # Plot the histogram & PDF
        sns.set(color_codes=True)
        fig, ax = plt.subplots(1, 2, figsize=(15, 9))
        # Plot histogram
        ax[0].hist(data, density=True, bins=len(shared_AR), label=label)
        ax[0].legend(loc="upper right", fontsize=16)
        ax[0].set_xlabel('aspect ratio', fontsize=18)
        ax[0].set_ylabel('frequency', fontsize=18)
        ax[0].tick_params(labelsize=14)
        if iphase is not None:
            ax[0].set_title(f'Phase {iphase}')

        # Plot PDF
        ypdf2 = ar_lognorm.pdf(grain_AR)
        """area = np.trapz(ypdf2, grain_AR)
        if np.isclose(area, 0.0):
            logging.debug('Small area for aspect ratio of grains.')
            logging.debug(ypdf2, grain_AR)
            area = 1.0
        ypdf2 /= area"""
        ax[1].plot(grain_AR, ypdf2, linestyle='-', linewidth=3.0, label=label[0])
        ax[1].fill_between(grain_AR, 0, ypdf2, alpha=0.3)
        if particles:
            ypdf1 = par_lognorm.pdf(par_AR)
            """area = np.trapz(ypdf1, par_AR)
            ypdf1 /= area"""
            ax[1].plot(par_AR, ypdf1, linestyle='-', linewidth=3.0, label='Particles')
            ax[1].fill_between(par_AR, 0, ypdf1, alpha=0.3)
        if ar_param is not None:
            x0 = np.min(grain_AR)
            x1 = np.max(grain_AR)
            if particles:
                x0 = min(x0, np.min(par_AR))
                x1 = max(x1, np.max(par_AR))
            x = np.linspace(x0, x1, num=100)
            y = lognorm.pdf(x, ar_param[0], loc=ar_param[1], scale=ar_param[2])
            """area = np.trapz(y, x)
            y /= area"""
            ax[1].plot(x, y, '--k', label='Experiment')

        ax[1].legend(loc="upper right", fontsize=16)
        ax[1].set_xlabel('aspect ratio', fontsize=18)
        ax[1].set_ylabel('density', fontsize=18)
        ax[1].tick_params(labelsize=14)
        if iphase is not None:
            ax[1].set_title(f'Phase {iphase}')
        if save_files:
            fname = "aspect_ratio_comp.png"
            plt.savefig(fname, bbox_inches="tight")
            print(f"    '{fname}' is placed in the current working directory\n")
        plt.show()
        return

def plot_init_stats(stats_dict,
                    gs_data=None, ar_data=None,
                    gs_param=None, ar_param=None,
                    save_files=False, silent=False):

    """
    Plot initial microstructure descriptors (grain size and aspect ratio) based on user-defined statistics.

    Parameters
    ----------
    stats_dict : dict
        Dictionary containing initial microstructure statistics. Expected keys:
        - "Equivalent diameter": dict with 'sig', 'scale', optionally 'loc', 'cutoff_min', 'cutoff_max'
        - "Aspect ratio": dict with 'sig', 'scale', optionally 'loc', 'cutoff_min', 'cutoff_max' (for elongated grains)
        - "Grain type": str, one of "Equiaxed", "Elongated", or "Free"
        - "Semi axes": dict with 'scale', 'sig', 'cutoff_min', 'cutoff_max' (for free grains)
        - "Phase": dict with 'Number' and 'Name', optional
    gs_data : array-like, optional
        Experimental equivalent diameter data. Default is None.
    ar_data : array-like, optional
        Experimental aspect ratio data. Default is None.
    gs_param : tuple, optional
        Parameters (s, loc, scale, min, max) for lognormal distribution of experimental equivalent diameters. Default is None.
    ar_param : tuple, optional
        Parameters (s, loc, scale, min, max) for lognormal distribution of experimental aspect ratios. Default is None.
    save_files : bool, optional
        If True, save the figure to file "Input_distribution.png". Default is False.
    silent : bool, optional
        If True, return the figure object instead of displaying it. Default is False.

    Returns
    -------
    fig : matplotlib.figure.Figure, optional
        The figure object if `silent=True`.

    Notes
    -----
    - The function automatically selects plotting style depending on "Grain type":
        - "Equiaxed": only equivalent diameter distribution
        - "Elongated": both equivalent diameter and aspect ratio distributions
        - "Free": compute aspect ratio from semi-axes and rotation axis
    - Vertical dashed lines mark the minimum and maximum cut-offs from `stats_dict`.
    - Overlays experimental data (histogram) and lognormal fits if `gs_data` or `ar_data` are provided.
    - Uses lognormal PDFs for both grain size and aspect ratio.
    """
    def plot_lognorm(x, sig, loc, scale, axis):
        """
        Plot a log-normal probability density function (PDF) on a given matplotlib axis

        Parameters
        ----------
        x : array-like
            Points at which to evaluate the PDF.
        sig : float
            Shape parameter (standard deviation of log of the variable).
        loc : float
            Location parameter (shifts the distribution along x-axis).
        scale : float
            Scale parameter (exp(mean of log of the variable)).
        axis : matplotlib.axes.Axes
            Matplotlib axis to plot the PDF on.

        Returns
        -------
        None
            Adds plot elements to the supplied axes.
        """
        y = lognorm.pdf(x, sig, loc=loc, scale=scale)
        """area = np.trapz(y, xv)
        if np.isclose(area, 0.0):
            area = 1.
        y /= area"""
        axis.plot(x, y, linestyle='-', linewidth=3.0, label='Output stats')
        axis.fill_between(x, 0, y, alpha=0.3)

    # Extract grain diameter statistics info from input file
    sd = stats_dict["Equivalent diameter"]["sig"]
    scale = stats_dict["Equivalent diameter"]["scale"]
    if 'loc' in stats_dict["Equivalent diameter"].keys():
        loc = stats_dict["Equivalent diameter"]["loc"]
    else:
        loc = 0.

    dia_cutoff_min = stats_dict["Equivalent diameter"]["cutoff_min"]
    dia_cutoff_max = stats_dict["Equivalent diameter"]["cutoff_max"]

    if "Phase" in stats_dict.keys():
        title = (f'Microstructure statistics of phase {stats_dict["Phase"]["Number"]} '
                 f'({stats_dict["Phase"]["Name"]})')
    else:
        title = ('Microstructure statistics')

    x_lim_eqd = dia_cutoff_max * 1.5
    if gs_param is not None:
        x_lim_eqd = max(x_lim_eqd, gs_param[4]*1.1)

    # Compute the Log-normal PDF
    xaxis = np.linspace(0.1, x_lim_eqd, 1000)
    ypdf = lognorm.pdf(xaxis, sd, loc=loc, scale=scale)
    # normalize density to region between min and max cutoff
    ind = np.nonzero(np.logical_and(xaxis >= dia_cutoff_min, xaxis <= dia_cutoff_max))[0]
    """if gs_data is None:
        area = np.trapz(ypdf[ind], xaxis[ind])
        if np.isclose(area, 0.0):
            area = 1.
        ypdf /= area"""
    # set colorcodes
    sns.set(color_codes=True)
    if stats_dict["Grain type"] == "Equiaxed":
        plt.figure(figsize=(8, 6))
        ax = plt.subplot(111)
        # plt.ion()

        # Plot grain size distribution
        ax.axvline(dia_cutoff_min, linestyle='--', linewidth=3.0,
                   label='Minimum cut-off: {:.2f}'.format(dia_cutoff_min))
        ax.axvline(dia_cutoff_max, linestyle='--', linewidth=3.0,
                   label='Maximum cut-off: {:.2f}'.format(dia_cutoff_max))
        plt.plot(xaxis, ypdf, linestyle='-', linewidth=3.0, label='Input stats')
        ax.fill_between(xaxis[ind], 0, ypdf[ind], alpha=0.3)
        ax.set_xlim(left=0.0, right=x_lim_eqd)
        ax.set_xlabel('Equivalent diameter (μm)', fontsize=14)
        ax.set_ylabel('Density', fontsize=14)
        ax.tick_params(labelsize=12)
        if gs_data is not None:
            idata = np.nonzero(gs_data < x_lim_eqd)[0]
            ax.hist(gs_data[idata], bins=80, density=True, label='Experimental data')
        if gs_param is not None:
            if len(gs_param) < 5:
                xv = xaxis
            else:
                xv = np.linspace(gs_param[3], gs_param[4], 200)
            plot_lognorm(xv, gs_param[0], gs_param[1], gs_param[2], ax[0])
        plt.title(title, fontsize=18)
        plt.legend(fontsize=12)
    elif stats_dict["Grain type"] in ["Elongated"]:
        # Extract grain aspect ratio descriptors from input file
        sd_AR = stats_dict["Aspect ratio"]["sig"]
        scale_AR = stats_dict["Aspect ratio"]["scale"]
        if 'loc' in stats_dict["Aspect ratio"].keys():
            loc_AR = stats_dict["Aspect ratio"]["loc"]
        else:
            loc_AR = 0.0
        ar_cutoff_min = stats_dict["Aspect ratio"]["cutoff_min"]
        ar_cutoff_max = stats_dict["Aspect ratio"]["cutoff_max"]

        x_lim_ar = ar_cutoff_max * 3
        if ar_param is not None:
            x_lim_ar = max(x_lim_ar, ar_param[4] * 1.1)

        # Plot grain size distribution
        fig, ax = plt.subplots(2, 1, figsize=(8, 9))
        ax[0].axvline(dia_cutoff_min, linestyle='--', linewidth=3.0,
                      label='Minimum cut-off: {:.2f}'.format(dia_cutoff_min))
        ax[0].axvline(dia_cutoff_max, linestyle='--', linewidth=3.0,
                      label='Maximum cut-off: {:.2f}'.format(dia_cutoff_max))
        ax[0].plot(xaxis, ypdf, linestyle='-', linewidth=3.0, label='Input stats')
        ax[0].fill_between(xaxis[ind], 0, ypdf[ind], alpha=0.3)
        ax[0].set_xlim(left=0.0, right=x_lim_eqd)
        ax[0].set_xlabel('Equivalent diameter (μm)', fontsize=14)
        ax[0].set_ylabel('Density', fontsize=14)
        ax[0].tick_params(labelsize=12)
        if gs_data is not None:
            ax[0].hist(gs_data, bins=80, density=True, label='experimental data')
        if gs_param is not None:
            if len(gs_param) < 5:
                xv = xaxis
            else:
                xv = np.linspace(gs_param[3], gs_param[4], 200)
            plot_lognorm(xv, gs_param[0], gs_param[1], gs_param[2], ax[0])
        ax[0].legend(fontsize=12)
        ax[0].set_title(title, fontsize=18)

        # Plot aspect ratio statistics
        # Compute the Log-normal PDF
        xaxis = np.linspace(0.5 * ar_cutoff_min, 2 * ar_cutoff_max, 500)
        ypdf = lognorm.pdf(xaxis, sd_AR, loc=loc_AR, scale=scale_AR)
        # normalize density to region between min and max cutoff
        ind = np.nonzero(np.logical_and(xaxis >= ar_cutoff_min, xaxis <= ar_cutoff_max))[0]
        """if ar_data is None:
            area = np.trapz(ypdf[ind], xaxis[ind])
            if np.isclose(area, 0.0):
                area = 1.
            ypdf /= area"""
        ax[1].axvline(ar_cutoff_min, linestyle='--', linewidth=3.0,
                      label='Minimum cut-off: {:.2f}'.format(ar_cutoff_min))
        ax[1].axvline(ar_cutoff_max, linestyle='--', linewidth=3.0,
                      label='Maximum cut-off: {:.2f}'.format(ar_cutoff_max))
        ax[1].plot(xaxis, ypdf, linestyle='-', linewidth=3.0, label='Input stats')
        ax[1].fill_between(xaxis[ind], 0, ypdf[ind], alpha=0.3)
        ax[1].set_xlim(left=0.0, right=x_lim_ar)
        ax[1].set_xlabel('Aspect ratio', fontsize=14)
        ax[1].set_ylabel('Density', fontsize=14)
        ax[1].tick_params(labelsize=12)
        if ar_data is not None:
            ax[1].hist(ar_data, bins=15, density=True, label='Experimental data')
        if ar_param is not None:
            if len(gs_param) < 5:
                xv = xaxis
            else:
                xv = np.linspace(ar_param[3], ar_param[4], 200)
            plot_lognorm(xv, ar_param[0], ar_param[1], ar_param[2], ax[1])
        ax[1].legend(fontsize=12)
    elif stats_dict["Grain type"] in ["Free"]:
        # Compute reference grain aspect ratio descriptors from stats dict
        # Identify most likely rotation axis of ellepsoid with free semi-axes
        from kanapy.rve_stats import find_rot_axis
        semi_axs = stats_dict["Semi axes"]["scale"]
        cut_min = stats_dict["Semi axes"]["cutoff_min"]
        cut_max = stats_dict["Semi axes"]["cutoff_max"]
        irot = find_rot_axis(semi_axs[0], semi_axs[1], semi_axs[2])
        if irot == 0:
            ar_scale = 2.0 * semi_axs[0] / (semi_axs[1] + semi_axs[2])
            ar_cutoff_min = 2.0 * cut_min[0] / (cut_min[1] + cut_min[2])
            ar_cutoff_max = 2.0 * cut_max[0] / (cut_max[1] + cut_max[2])
        elif irot == 1:
            ar_scale = 2.0 * semi_axs[1] / (semi_axs[0] + semi_axs[2])
            ar_cutoff_min = 2.0 * cut_min[1] / (cut_min[0] + cut_min[2])
            ar_cutoff_max = 2.0 * cut_max[1] / (cut_max[0] + cut_max[2])
        elif irot == 2:
            ar_scale = 2.0 * semi_axs[2] / (semi_axs[1] + semi_axs[0])
            ar_cutoff_min = 2.0 * cut_min[2] / (cut_min[1] + cut_min[0])
            ar_cutoff_max = 2.0 * cut_max[2] / (cut_max[1] + cut_max[0])
        else:
            raise ValueError('Rotation axis not identified properly')
        ar_sig = stats_dict["Semi axes"]["sig"][irot]

        fig, ax = plt.subplots(2, 1, figsize=(8, 10))

        # Plot grain size distribution
        ax[0].axvline(dia_cutoff_min, linestyle='--', linewidth=3.0,
                      label='Minimum cut-off: {:.2f}'.format(dia_cutoff_min))
        ax[0].axvline(dia_cutoff_max, linestyle='--', linewidth=3.0,
                      label='Maximum cut-off: {:.2f}'.format(dia_cutoff_max))
        ax[0].plot(xaxis, ypdf, linestyle='-', linewidth=3.0, label='Input stats')
        ax[0].fill_between(xaxis[ind], 0, ypdf[ind], alpha=0.3)
        ax[0].set_xlim(left=0.0, right=x_lim_eqd)
        ax[0].set_xlabel('Equivalent diameter (μm)', fontsize=14)
        ax[0].set_ylabel('Density', fontsize=14)
        ax[0].tick_params(labelsize=12)
        if gs_data is not None:
            ax[0].hist(gs_data, bins=80, density=True, label='Experimental data')
        if gs_param is not None:
            if len(gs_param) < 5:
                xv = xaxis
            else:
                xv = np.linspace(gs_param[3], gs_param[4], 200)
            plot_lognorm(xv, gs_param[0], gs_param[1], gs_param[2], ax[0])
        ax[0].legend(fontsize=12)
        ax[0].set_title(title, fontsize=18)

        # Plot aspect ratio statistics
        # Compute the Log-normal PDF
        xaxis = np.linspace(0.5 * ar_cutoff_min, 2 * ar_cutoff_max, 500)
        ypdf = lognorm.pdf(xaxis, ar_sig, scale=ar_scale)
        # normalize density to region between min and max cutoff
        ind = np.nonzero(np.logical_and(xaxis >= ar_cutoff_min, xaxis <= ar_cutoff_max))[0]
        """area = np.trapz(ypdf[ind], xaxis[ind])
        if np.isclose(area, 0.0):
            area = 1.
        ypdf /= area"""
        ax[1].axvline(ar_cutoff_min, linestyle='--', linewidth=3.0,
                      label='Minimum cut-off: {:.2f}'.format(ar_cutoff_min))
        ax[1].axvline(ar_cutoff_max, linestyle='--', linewidth=3.0,
                      label='Maximum cut-off: {:.2f}'.format(ar_cutoff_max))
        ax[1].plot(xaxis, ypdf, linestyle='-', linewidth=3.0, label='Input stats')
        ax[1].fill_between(xaxis[ind], 0, ypdf[ind], alpha=0.3)
        ax[1].set_xlabel('Aspect ratio', fontsize=14)
        ax[1].set_ylabel('Density', fontsize=14)
        ax[1].tick_params(labelsize=12)
        if ar_data is not None:
            ax[1].hist(ar_data, bins=15, density=True, label='Experimental data')
        if ar_param is not None:
            if len(gs_param) < 5:
                xv = xaxis
            else:
                xv = np.linspace(ar_param[3], ar_param[4], 200)
            plot_lognorm(xv, ar_param[0], ar_param[1], ar_param[2], ax[1])
        ax[1].legend(fontsize=12)
    else:
        raise ValueError('Value for "Grain_type" must be either "Equiaxed" or "Elongated".')

    if silent:
        return fig
    else:
        plt.show(block=True)
        if save_files:
            fig.savefig("Input_distribution.png", bbox_inches="tight")
            plt.draw()
            plt.pause(0.001)
            input("Press [enter] to continue")
            print("Input_distribution.png saved in the current working directory\n")


def plot_stats_dict(sdict, title=None, save_files=False):
    """
    Plot statistical data on semi-axes of effective ellipsoids in RVE as histogram

    Parameters
    ----------
    sdict : dict
        Dictionary containing semi-axis data and log-normal parameters.
        Keys should include 'a', 'b', 'c', and their corresponding '_sig' and '_scale'.
    title : str, optional
        Title for the plot
    save_files : bool, optional
        Whether to save the plot as PNG in the current working directory

    Returns
    -------
    None
        Draws the plot without returning a figure handle.
    """
    shared_bins = np.histogram_bin_edges(sdict['eqd'], bins='fd')
    binNum = len(shared_bins)
    # Plot the histogram & PDF for equivalent diameter
    sns.set(color_codes=True)
    # Plot PDF

    loc = 0.0
    """
    sig = sdict['eqd_sig']
    sc = sdict['eqd_scale']
    xval = np.linspace(np.min(sdict['eqd']), np.max(sdict['eqd']), 50, endpoint=True)
    ypdf = lognorm.pdf(xval, sig, loc=loc, scale=sc)
    plt.figure(figsize=(12, 9))
    plt.plot(xval, ypdf, linestyle='-', linewidth=3.0, label='PDF')
    plt.fill_between(xval, 0, ypdf, alpha=0.3)
    # Plot histogram
    plt.hist(sdict['eqd'], density=True, bins=binNum, label='Data')
    plt.legend(loc="upper right", fontsize=16)
    plt.xlabel('equivalent diameter (μm)', fontsize=16)
    plt.ylabel('density', fontsize=16)
    plt.tick_params(labelsize=14)
    if title is not None:
        plt.title(title, fontsize=20)
    if save_files:
        if title is None:
            fname = 'equiv_diameter.png'
        else:
            fname = f'equiv_diameter_{title}.png'
        plt.savefig(fname, bbox_inches="tight")
        print(f"    '{fname}' is placed in the current working directory\n")
    plt.show()
    """

    # plot statistics of semi-axes
    cts = []
    val = []
    xmin_gl = np.inf
    xmax_gl = 0.
    label = []
    nb = 0
    for key in ['a', 'b', 'c']:
        counts, bins = np.histogram(sdict[key])
        cts.append(counts)
        val.append(bins[:-1])
        label.append(f'Semi-axis {key}')
        nb = np.maximum(nb, len(bins))
        xmin_gl = min(xmin_gl, min(sdict[key]))
        xmax_gl = max(xmax_gl, max(sdict[key]))

    # Plot the histogram & PDF
    sns.set(color_codes=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    # Plot histogram
    """ax[0].hist(val, weights=cts, density=False, bins=nb, label=label)
    ax[0].legend(loc="upper right", fontsize=12)
    ax[0].set_xlabel('length of semi-axis (μm)', fontsize=14)
    ax[0].set_ylabel('frequency', fontsize=14)
    ax[0].tick_params(labelsize=12)"""
    # Plot PDF
    xval = np.linspace(xmin_gl, xmax_gl, 50, endpoint=True)
    for i, key in enumerate(['a', 'b', 'c']):
        ypdf = lognorm.pdf(xval, sdict[f'{key}_sig'], loc=loc, scale=sdict[f'{key}_scale'])
        ax.plot(xval, ypdf, linestyle='-', linewidth=3.0, label=label[i])
        ax.fill_between(xval, ypdf, alpha=0.3)
    ax.legend(loc="upper right", fontsize=12)
    ax.set_xlabel('Length of semi-axis (μm)', fontsize=14)
    ax.set_ylabel('Density', fontsize=14)
    ax.tick_params(labelsize=12)
    if title is not None:
        ax.set_title(title, fontsize=16)
        #ax[1].set_title(title, fontsize=16)
    if save_files:
        if title is None:
            fname = 'semi_axes.png'
        else:
            fname = f'semi_axes_{title}.png'
        plt.savefig(fname, bbox_inches="tight")
        print(f"    '{fname}' is placed in the current working directory\n")
    plt.show()
    return

def plot_stats(
    stats_data: Dict[str, Any],
    *,
    figsize: Tuple[float, float] = (18, 10),
    n_points_sa: int = 200,
    n_points_other: int = 500,
    show: bool = True,
) -> plt.Figure:
    """
    Plot fitted lognormal PDFs for semi-axes (a,b,c), aspect ratio, and equivalent diameter
    for initial vs regridded microstructures.

    Parameters
    ----------
    stats_data
        Dict with structure:
        - stats_data['semi_axes']['initial'/'regridded'] contains:
          a,b,c arrays + {a,b,c}_sig + {a,b,c}_scale + xmin_gl + xmax_gl
        - stats_data['aspect']['initial'/'regridded'] contains:
          ar array + ar_sig + ar_scale + xmin_ar_i/xmax_ar_i + xmin_ar_r/xmax_ar_r
        - stats_data['eq_diam']['initial'/'regridded'] contains:
          eqd array + eqd_sig + eqd_scale + xmin_eq_i/xmax_eq_i + xmin_eq_r/xmax_eq_r
    figsize
        Figure size (width, height).
    n_points_sa
        Number of x samples for semi-axes PDFs.
    n_points_other
        Number of x samples for aspect/eqd PDFs.
    show : bool, optional
        Display the completed plot interactively.

    Returns
    -------
    fig
        Matplotlib Figure object. Caller can save/show/close.
    """
    sa_i = stats_data["semi_axes"]["initial"]
    sa_r = stats_data["semi_axes"]["regridded"]
    ar_i = stats_data["aspect"]["initial"]
    ar_r = stats_data["aspect"]["regridded"]
    eq_i = stats_data["eq_diam"]["initial"]
    eq_r = stats_data["eq_diam"]["regridded"]

    # Global x-ranges for fair comparisons
    xmin_sa = float(min(sa_i.get("xmin_gl"), sa_r.get("xmin_gl")))
    xmax_sa = float(max(sa_i.get("xmax_gl"), sa_r.get("xmax_gl")))

    xmin_ar = float(min(ar_i.get("xmin_ar_i"), ar_r.get("xmin_ar_r")))
    xmax_ar = float(max(ar_i.get("xmax_ar_i"), ar_r.get("xmax_ar_r")))

    xmin_eq = float(min(eq_i.get("xmin_eq_i"), eq_r.get("xmin_eq_r")))
    xmax_eq = float(max(eq_i.get("xmax_eq_i"), eq_r.get("xmax_eq_r")))

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = GridSpec(nrows=3, ncols=2, figure=fig, hspace=0.35, wspace=0.25)

    ax_sa_i = fig.add_subplot(gs[0, 0])
    ax_sa_r = fig.add_subplot(gs[0, 1], sharex=ax_sa_i, sharey=ax_sa_i)

    ax_ar_i = fig.add_subplot(gs[1, 0])
    ax_ar_r = fig.add_subplot(gs[1, 1], sharex=ax_ar_i, sharey=ax_ar_i)

    ax_eq_i = fig.add_subplot(gs[2, 0])
    ax_eq_r = fig.add_subplot(gs[2, 1], sharex=ax_eq_i, sharey=ax_eq_i)

    # -----------------------------
    # Semi-axes (a,b,c)
    # -----------------------------
    x_sa = np.linspace(xmin_sa, xmax_sa, n_points_sa, endpoint=True)
    max_pdf_sa = 0.0

    for key in ("a", "b", "c"):
        sig = float(sa_i.get(f"{key}_sig"))
        scl = float(sa_i.get(f"{key}_scale"))
        y = lognorm.pdf(x_sa, sig, loc=0.0, scale=scl)
        max_pdf_sa = max(max_pdf_sa, float(np.max(y)))
        ax_sa_i.plot(x_sa, y, linewidth=3.0, label=f"Semi-axis {key}")
        ax_sa_i.fill_between(x_sa, y, alpha=0.3)

    for key in ("a", "b", "c"):
        sig = float(sa_r.get(f"{key}_sig"))
        scl = float(sa_r.get(f"{key}_scale"))
        y = lognorm.pdf(x_sa, sig, loc=0.0, scale=scl)
        max_pdf_sa = max(max_pdf_sa, float(np.max(y)))
        ax_sa_r.plot(x_sa, y, linewidth=3.0, label=f"Semi-axis {key}")
        ax_sa_r.fill_between(x_sa, y, alpha=0.3)

    for ax, title in ((ax_sa_i, "Initial Microstructure"), (ax_sa_r, "Regridded Microstructure")):
        ax.set_title(title, fontsize=16)
        ax.set_xlabel("Length of semi-axis (μm)", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.legend(loc="upper right", fontsize=12)
        ax.set_xlim(xmin_sa, xmax_sa)
        ax.set_ylim(0.0, 1.05 * max_pdf_sa)

    # -----------------------------
    # Aspect ratio
    # -----------------------------
    x_ar = np.linspace(xmin_ar, xmax_ar, n_points_other)
    y_ar_i = lognorm.pdf(x_ar, float(ar_i.get("ar_sig")), loc=0.0, scale=float(ar_i.get("ar_scale")))
    y_ar_r = lognorm.pdf(x_ar, float(ar_r.get("ar_sig")), loc=0.0, scale=float(ar_r.get("ar_scale")))
    max_pdf_ar = max(float(np.max(y_ar_i)), float(np.max(y_ar_r)))

    ax_ar_i.plot(x_ar, y_ar_i, linewidth=3.0)
    ax_ar_i.fill_between(x_ar, y_ar_i, alpha=0.3)
    ax_ar_r.plot(x_ar, y_ar_r, linewidth=3.0)
    ax_ar_r.fill_between(x_ar, y_ar_r, alpha=0.3)

    for ax in (ax_ar_i, ax_ar_r):
        ax.set_xlabel("Aspect ratio (μm)", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_xlim(xmin_ar, xmax_ar)
        ax.set_ylim(0.0, 1.05 * max_pdf_ar)

    # -----------------------------
    # Equivalent diameter
    # -----------------------------
    x_eq = np.linspace(xmin_eq, xmax_eq, n_points_other)
    y_eq_i = lognorm.pdf(x_eq, float(eq_i.get("eqd_sig")), loc=0.0, scale=float(eq_i.get("eqd_scale")))
    y_eq_r = lognorm.pdf(x_eq, float(eq_r.get("eqd_sig")), loc=0.0, scale=float(eq_r.get("eqd_scale")))
    max_pdf_eq = max(float(np.max(y_eq_i)), float(np.max(y_eq_r)))

    ax_eq_i.plot(x_eq, y_eq_i, linewidth=3.0)
    ax_eq_i.fill_between(x_eq, y_eq_i, alpha=0.3)
    ax_eq_r.plot(x_eq, y_eq_r, linewidth=3.0)
    ax_eq_r.fill_between(x_eq, y_eq_r, alpha=0.3)

    for ax in (ax_eq_i, ax_eq_r):
        ax.set_xlabel("Equivalent diameter (μm)", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_xlim(xmin_eq, xmax_eq)
        ax.set_ylim(0.0, 1.05 * max_pdf_eq)

    if show:
        plt.show()
    return fig

def plot_stats_overlay(
    stats_data: Dict[str, Any],
    *,
    # --- labels (user-facing) ---
    label_initial: str = "Initial",
    label_regridded: str = "Regridded",   # e.g. "Cold rolled"
    # --- figure ---
    figsize: Tuple[float, float] = (16, 11),
    n_points_sa: int = 300,
    n_points_other: int = 600,
    lw: float = 3.0,
    # --- Semi-axes appearance ---
    fill_sa: bool = True,
    alpha_sa_initial: float = 0.18,
    alpha_sa_regridded: float = 0.03,
    alpha_line_initial: float = 1.0,
    alpha_line_regridded: float = 0.30,
    # --- Other plots appearance ---
    fill_other: bool = True,
    alpha_other_initial: float = 0.12,
    alpha_other_regridded: float = 0.05,
    # --- Legend styling ---
    legend_fancybox: bool = True,         # rounded corners
    legend_handlelength: float = 4.2,     # longer samples so dashes are visible
    legend_handletextpad: float = 0.8,
    legend_borderpad: float = 0.6,
    show: bool = True,
) -> plt.Figure:
    """
    Plot microstructure statistics as fitted lognormal PDFs with state overlays.

    The function visualizes the distributions of (i) ellipsoidal semi-axes ``a, b, c``,
    (ii) aspect ratio, and (iii) equivalent diameter for two states (typically
    an initial microstructure and a processed/regridded snapshot). All curves are
    plotted as lognormal probability density functions (PDFs) using parameters
    stored in ``stats_data``.

    Semi-axes readability strategy
    ------------------------------
    The semi-axes subplot overlays six curves (3 axes × 2 states). To keep the plot
    interpretable:

    * Color encodes the semi-axis component (``a``, ``b``, ``c``).
    * Line style encodes state (solid = ``label_initial``, dashed = ``label_regridded``).
    * Optional fills under the curves provide an additional separation cue:
      ``alpha_sa_initial`` is stronger; ``alpha_sa_regridded`` is intentionally
      small (nearly transparent).
    * A single legend box is placed in the top-right corner with three rows
      (``a``, ``b``, ``c``). Each row shows a tuple handle containing both the
      solid and dashed line samples for the same color. The legend uses rounded
      corners when ``legend_fancybox=True``.

    Parameters
    ----------
    stats_data : dict
        Statistics container produced by your workflow (e.g.,
        ``build_and_save_stats_data``). Expected structure::

            stats_data["semi_axes"]["initial"|"regridded"]:
                { "a_sig", "a_scale", "b_sig", "b_scale", "c_sig", "c_scale",
                  "xmin_gl", "xmax_gl", ... }

            stats_data["aspect"]["initial"|"regridded"]:
                { "ar_sig", "ar_scale", "xmin_ar_i"|"xmin_ar_r",
                  "xmax_ar_i"|"xmax_ar_r", ... }

            stats_data["eq_diam"]["initial"|"regridded"]:
                { "eqd_sig", "eqd_scale", "xmin_eq_i"|"xmin_eq_r",
                  "xmax_eq_i"|"xmax_eq_r", ... }

        Only the lognormal parameters and x-range keys are required by this
        function.

    label_initial : str, optional
        Display name for the initial state (used in titles/legends), by default
        ``"Initial"``.
    label_regridded : str, optional
        Display name for the second state (e.g. ``"Regridded"``, ``"Cold rolled"``),
        by default ``"Regridded"``.

    figsize : (float, float), optional
        Figure size in inches, by default ``(16, 11)``.
    n_points_sa : int, optional
        Number of x-samples used to evaluate semi-axis PDFs, by default ``300``.
    n_points_other : int, optional
        Number of x-samples used to evaluate aspect ratio and equivalent diameter
        PDFs, by default ``600``.
    lw : float, optional
        Line width for all curves, by default ``3.0``.

    fill_sa : bool, optional
        If True, fill under the semi-axis curves, by default True.
    alpha_sa_initial : float, optional
        Alpha (opacity) for the filled area under initial semi-axis curves.
        0.0 is fully transparent and 1.0 is opaque, by default ``0.18``.
    alpha_sa_regridded : float, optional
        Alpha (opacity) for the filled area under regridded/processed semi-axis
        curves. Keep small (e.g. 0.0–0.05) to avoid clutter, by default ``0.03``.
    alpha_line_initial : float, optional
        Alpha (opacity) for initial lines, by default ``1.0``.
    alpha_line_regridded : float, optional
        Alpha (opacity) for regridded/processed dashed lines, by default ``0.30``.

    fill_other : bool, optional
        If True, fill under aspect ratio and equivalent diameter curves, by default True.
    alpha_other_initial : float, optional
        Alpha for fills under initial aspect ratio / eq. diameter curves, by default ``0.12``.
    alpha_other_regridded : float, optional
        Alpha for fills under regridded/processed aspect ratio / eq. diameter curves,
        by default ``0.05``.

    legend_fancybox : bool, optional
        If True, use rounded legend corners, by default True.
    legend_handlelength : float, optional
        Length of legend line samples. Increase this to make dashes more visible,
        by default ``4.2``.
    legend_handletextpad : float, optional
        Spacing between handle and text in the legend, by default ``0.8``.
    legend_borderpad : float, optional
        Padding inside the legend frame, by default ``0.6``.

    show : bool, optional
        If True, calls ``plt.show()`` before returning, by default True.

    Returns
    -------
    matplotlib.figure.Figure
        The generated Matplotlib figure. The caller may further customize, save,
        or close it.

    Notes
    -----
    * Aspect ratio is dimensionless and is labeled as ``(-)``.
    * The x-ranges for each metric are chosen as the global min/max across both
      states to enable fair comparisons.

    Examples
    --------
    Basic usage with custom label for the second state::

        fig = plot_stats_overlay(
            stats_data,
            label_regridded="Cold rolled",
            alpha_line_regridded=0.20,
            alpha_sa_regridded=0.01,
            legend_handlelength=5.0,
            show=True,
        )
        fig.savefig("figures/stats_overlay.png", dpi=250, bbox_inches="tight")
    """
    sa_i = stats_data["semi_axes"]["initial"]
    sa_r = stats_data["semi_axes"]["regridded"]
    ar_i = stats_data["aspect"]["initial"]
    ar_r = stats_data["aspect"]["regridded"]
    eq_i = stats_data["eq_diam"]["initial"]
    eq_r = stats_data["eq_diam"]["regridded"]

    # -----------------------------
    # Global x-ranges for fair comparisons
    # -----------------------------
    xmin_sa = float(min(sa_i.get("xmin_gl"), sa_r.get("xmin_gl")))
    xmax_sa = float(max(sa_i.get("xmax_gl"), sa_r.get("xmax_gl")))

    xmin_ar = float(min(ar_i.get("xmin_ar_i"), ar_r.get("xmin_ar_r")))
    xmax_ar = float(max(ar_i.get("xmax_ar_i"), ar_r.get("xmax_ar_r")))

    xmin_eq = float(min(eq_i.get("xmin_eq_i"), eq_r.get("xmin_eq_r")))
    xmax_eq = float(max(eq_i.get("xmax_eq_i"), eq_r.get("xmax_eq_r")))

    # -----------------------------
    # Layout
    # -----------------------------
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = GridSpec(nrows=3, ncols=1, figure=fig, hspace=0.38)

    ax_sa = fig.add_subplot(gs[0, 0])
    ax_ar = fig.add_subplot(gs[1, 0])
    ax_eq = fig.add_subplot(gs[2, 0])

    # =========================================================
    # 1) Semi-axes (a,b,c)
    # =========================================================
    x_sa = np.linspace(xmin_sa, xmax_sa, n_points_sa, endpoint=True)

    axis_colors: Dict[str, str] = {}
    max_pdf_sa = 0.0

    # Initial: solid + stronger fill
    for key in ("a", "b", "c"):
        sig = float(sa_i[f"{key}_sig"])
        scl = float(sa_i[f"{key}_scale"])
        y = lognorm.pdf(x_sa, sig, loc=0.0, scale=scl)

        line_i, = ax_sa.plot(
            x_sa, y,
            linewidth=lw,
            linestyle="-",
            alpha=alpha_line_initial,
        )
        axis_colors[key] = line_i.get_color()

        if fill_sa and alpha_sa_initial > 0:
            ax_sa.fill_between(x_sa, y, alpha=alpha_sa_initial, color=axis_colors[key])

        max_pdf_sa = max(max_pdf_sa, float(np.max(y)))

    # Regridded-like: dashed + transparent fill + transparent line
    for key in ("a", "b", "c"):
        sig = float(sa_r[f"{key}_sig"])
        scl = float(sa_r[f"{key}_scale"])
        y = lognorm.pdf(x_sa, sig, loc=0.0, scale=scl)

        ax_sa.plot(
            x_sa, y,
            linewidth=lw,
            linestyle="--",
            color=axis_colors[key],
            alpha=alpha_line_regridded,
        )

        if fill_sa and alpha_sa_regridded > 0:
            ax_sa.fill_between(
                x_sa, y,
                alpha=alpha_sa_regridded,
                color=axis_colors[key],
            )

        max_pdf_sa = max(max_pdf_sa, float(np.max(y)))

    ax_sa.set_title(f"Semi-axes (a, b, c) — {label_initial} vs {label_regridded}", fontsize=16)
    ax_sa.set_xlabel("Length of semi-axis (μm)", fontsize=14)
    ax_sa.set_ylabel("Density", fontsize=14)
    ax_sa.tick_params(labelsize=12)
    ax_sa.set_xlim(xmin_sa, xmax_sa)
    ax_sa.set_ylim(0.0, 1.05 * max_pdf_sa)

    # --- Single legend box (top-right): a/b/c each shows (solid, dashed) ---
    handles = []
    labels = []
    for key in ("a", "b", "c"):
        col = axis_colors[key]
        h_init = Line2D([0], [0], color=col, lw=lw, linestyle="-",  alpha=alpha_line_initial)
        h_reg  = Line2D([0], [0], color=col, lw=lw, linestyle="--", alpha=alpha_line_regridded)
        handles.append((h_init, h_reg))
        labels.append(key)

    ax_sa.legend(
        handles=handles,
        labels=labels,
        title=f"Semi-axis (solid={label_initial}, dashed={label_regridded})",
        loc="upper right",
        fontsize=11,
        title_fontsize=11,
        frameon=True,
        fancybox=legend_fancybox,          # rounded corners
        handlelength=legend_handlelength,  # make dashes obvious
        handletextpad=legend_handletextpad,
        borderpad=legend_borderpad,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.9)},
    )

    # =========================================================
    # 2) Aspect ratio
    # =========================================================
    x_ar = np.linspace(xmin_ar, xmax_ar, n_points_other, endpoint=True)
    y_ar_i = lognorm.pdf(x_ar, float(ar_i["ar_sig"]), loc=0.0, scale=float(ar_i["ar_scale"]))
    y_ar_r = lognorm.pdf(x_ar, float(ar_r["ar_sig"]), loc=0.0, scale=float(ar_r["ar_scale"]))
    max_pdf_ar = max(float(np.max(y_ar_i)), float(np.max(y_ar_r)))

    ax_ar.plot(x_ar, y_ar_i, linewidth=lw, linestyle="-",  label=label_initial,  alpha=alpha_line_initial)
    ax_ar.plot(x_ar, y_ar_r, linewidth=lw, linestyle="--", label=label_regridded, alpha=alpha_line_regridded)

    if fill_other:
        if alpha_other_initial > 0:
            ax_ar.fill_between(x_ar, y_ar_i, alpha=alpha_other_initial)
        if alpha_other_regridded > 0:
            ax_ar.fill_between(x_ar, y_ar_r, alpha=alpha_other_regridded)

    ax_ar.set_title(f"Aspect ratio — {label_initial} vs {label_regridded}", fontsize=16)
    ax_ar.set_xlabel("Aspect ratio (-)", fontsize=14)
    ax_ar.set_ylabel("Density", fontsize=14)
    ax_ar.tick_params(labelsize=12)
    ax_ar.set_xlim(xmin_ar, xmax_ar)
    ax_ar.set_ylim(0.0, 1.05 * max_pdf_ar)
    ax_ar.legend(loc="upper right", fontsize=11, frameon=True, fancybox=legend_fancybox)

    # =========================================================
    # 3) Equivalent diameter
    # =========================================================
    x_eq = np.linspace(xmin_eq, xmax_eq, n_points_other, endpoint=True)
    y_eq_i = lognorm.pdf(x_eq, float(eq_i["eqd_sig"]), loc=0.0, scale=float(eq_i["eqd_scale"]))
    y_eq_r = lognorm.pdf(x_eq, float(eq_r["eqd_sig"]), loc=0.0, scale=float(eq_r["eqd_scale"]))
    max_pdf_eq = max(float(np.max(y_eq_i)), float(np.max(y_eq_r)))

    ax_eq.plot(x_eq, y_eq_i, linewidth=lw, linestyle="-",  label=label_initial,  alpha=alpha_line_initial)
    ax_eq.plot(x_eq, y_eq_r, linewidth=lw, linestyle="--", label=label_regridded, alpha=alpha_line_regridded)

    if fill_other:
        if alpha_other_initial > 0:
            ax_eq.fill_between(x_eq, y_eq_i, alpha=alpha_other_initial)
        if alpha_other_regridded > 0:
            ax_eq.fill_between(x_eq, y_eq_r, alpha=alpha_other_regridded)

    ax_eq.set_title(f"Equivalent diameter — {label_initial} vs {label_regridded}", fontsize=16)
    ax_eq.set_xlabel("Equivalent diameter (μm)", fontsize=14)
    ax_eq.set_ylabel("Density", fontsize=14)
    ax_eq.tick_params(labelsize=12)
    ax_eq.set_xlim(xmin_eq, xmax_eq)
    ax_eq.set_ylim(0.0, 1.05 * max_pdf_eq)
    ax_eq.legend(loc="upper right", fontsize=11, frameon=True, fancybox=legend_fancybox, borderpad=0.5)

    if show:
        plt.show()

    return fig

def plot_mean_ellipsoids_from_stats(
    stats_data: Mapping[str, Any],
    out_png: Optional[str | Path] = "figures/mean_ellipsoids_2panel.png",
    show: bool = True,
    nu: int = 90,
    nv: int = 50,
    wire_rstride: int = 3,
    wire_cstride: int = 3,
    axis_scale: float = 1.15,
):
    """
    Plot mean ellipsoids (initial vs regridded) side-by-side from stats_data dict.

    Expects:
      stats_data["semi_axes"]["initial"]["a"|"b"|"c"] : list/array
      stats_data["semi_axes"]["regridded"]["a"|"b"|"c"] : list/array
    Returns:
      matplotlib.figure.Figure

    Parameters
    ----------
    stats_data : dict
        Fitted statistics for initial and regridded states.
    out_png : str or pathlib.Path, optional
        Optional PNG destination.
    show : bool, optional
        Display the completed plot interactively.
    nu : int, optional
        Number of azimuth samples.
    nv : int, optional
        Number of polar samples.
    wire_rstride : int, optional
        Wireframe row stride.
    wire_cstride : int, optional
        Wireframe column stride.
    axis_scale : float, optional
        Display scale for the principal axes.

    Returns
    -------
    Figure
        Mean ellipsoids in the initial and regridded states.
    """

    def _ellipsoid_surface(a, b, c):
        """Sample the surface of an axis-aligned ellipsoid.

        Parameters
        ----------
        a : float
            First semi-axis length.
        b : float
            Second semi-axis length.
        c : float
            Third semi-axis length.

        Returns
        -------
        tuple
            Meshgrid arrays of x, y and z coordinates.
        """
        u = np.linspace(0.0, 2.0*np.pi, nu)
        v = np.linspace(0.0, np.pi, nv)
        uu, vv = np.meshgrid(u, v)
        x = a * np.sin(vv) * np.cos(uu)
        y = b * np.sin(vv) * np.sin(uu)
        z = c * np.cos(vv)
        return x, y, z

    def _draw_semi_axes(ax, a, b, c):
        # a=blue, b=orange, c=green
        """Draw the three principal semi-axes.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on.
        a : float
            First semi-axis length.
        b : float
            Second semi-axis length.
        c : float
            Third semi-axis length.

        Returns
        -------
        None
            Adds plot elements to the supplied axes.
        """
        col_a = "#2962FF"
        col_b = "#FB8C00"
        col_c = "#00C853"

        ax.quiver(0, 0, 0, a, 0, 0, color=col_a, linewidth=3.0, arrow_length_ratio=0.10)
        ax.quiver(0, 0, 0, 0, b, 0, color=col_b, linewidth=3.0, arrow_length_ratio=0.10)
        ax.quiver(0, 0, 0, 0, 0, c, color=col_c, linewidth=3.0, arrow_length_ratio=0.10)

        box = dict(facecolor="white", alpha=0.95, edgecolor="black", boxstyle="round,pad=0.25")
        ax.text2D(0.05, 0.92, f"a = {a/axis_scale:.2f}", transform=ax.transAxes,
                  color=col_a, fontsize=12, weight="bold", bbox=box)
        ax.text2D(0.05, 0.85, f"b = {b/axis_scale:.2f}", transform=ax.transAxes,
                  color=col_b, fontsize=12, weight="bold", bbox=box)
        ax.text2D(0.05, 0.78, f"c = {c/axis_scale:.2f}", transform=ax.transAxes,
                  color=col_c, fontsize=12, weight="bold", bbox=box)

    # ------------------ Validate + extract ------------------
    semi = stats_data["semi_axes"]

    a0 = float(np.mean(semi["initial"]["a"]))
    b0 = float(np.mean(semi["initial"]["b"]))
    c0 = float(np.mean(semi["initial"]["c"]))

    a1 = float(np.mean(semi["regridded"]["a"]))
    b1 = float(np.mean(semi["regridded"]["b"]))
    c1 = float(np.mean(semi["regridded"]["c"]))

    X0, Y0, Z0 = _ellipsoid_surface(a0, b0, c0)
    X1, Y1, Z1 = _ellipsoid_surface(a1, b1, c1)

    # Shared limits (fair comparison)
    max_extent = max(a0, b0, c0, a1, b1, c1)
    lim = (-max_extent, max_extent)

    # ------------------ Figure ------------------
    fig = plt.figure(figsize=(13, 6))
    axL = fig.add_subplot(1, 2, 1, projection="3d")
    axR = fig.add_subplot(1, 2, 2, projection="3d")

    # Ellipsoid colors (NOT blue/orange/green)
    col_init = "#9B59B6"  # purple
    col_regr = "#00B8D9"  # teal/cyan

    # Left (initial)
    axL.plot_surface(X0, Y0, Z0, color=col_init, alpha=0.12, linewidth=0)
    axL.plot_wireframe(X0, Y0, Z0, color=col_init, alpha=0.90, linewidth=0.8,
                       rstride=wire_rstride, cstride=wire_cstride)
    _draw_semi_axes(axL, axis_scale*a0, axis_scale*b0, axis_scale*c0)
    axL.set_title("Initial mean ellipsoid", pad=14)

    # Right (regridded)
    axR.plot_surface(X1, Y1, Z1, color=col_regr, alpha=0.12, linewidth=0)
    axR.plot_wireframe(X1, Y1, Z1, color=col_regr, alpha=0.90, linewidth=0.8,
                       rstride=wire_rstride, cstride=wire_cstride)
    _draw_semi_axes(axR, axis_scale*a1, axis_scale*b1, axis_scale*c1)
    axR.set_title("Regridded mean ellipsoid", pad=14)

    # Shared formatting
    for ax in (axL, axR):
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_zlim(lim)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=25, azim=-60)
        ax.set_box_aspect((1, 1, 1))

    fig.suptitle("Mean grain ellipsoids (side-by-side)", y=0.98)
    plt.tight_layout()

    # Save (optional)
    if out_png is not None:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=250, bbox_inches="tight")

    if show:
        plt.show()

    return fig
