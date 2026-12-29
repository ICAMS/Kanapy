# -*- coding: utf-8 -*-
"""
Subroutines for analysis of statistical descriptors of RVEs:
 * original particles (or their inner polyhedra)
 * voxel structure
 * polyhedral grain structure

@author: Alexander Hartmaier
ICAMS, Ruhr University Bochum, Germany
March 2024
"""
import logging
import copy
from pathlib import Path
from typing import Dict, List, Union, Any, Mapping, Tuple
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from .plotting import plot_stats_dict
from scipy import spatial
from dataclasses import dataclass


import json
import re
import numpy as np

def arr2mat(mc: Any) -> np.ndarray:
    """
    Convert a 6-element numpy array into a 3x3 symmetric matrix

    Parameters
    ----------
    mc : array-like of length 6
        Input array containing the elements of a symmetric matrix in Voigt notation:
        [M11, M22, M33, M23, M13, M12]

    Returns
    -------
    mat : ndarray of shape (3, 3)
        Symmetric 3x3 matrix corresponding to the input array
    """
    return np.array([[mc[0], mc[5], mc[4]],
                     [mc[5], mc[1], mc[3]],
                     [mc[4], mc[3], mc[2]]])


def con_fun(mc: Any) -> float:
    """
    Constraint function: penalizes non-positive-definite matrices

    For a symmetric matrix, all eigenvalues must be positive. This constraint
    returns a large negative value if the matrix has negative eigenvalues.

    Parameters
    ----------
    mc : array-like of length 6
        Input array representing a symmetric 3x3 matrix in Voigt notation

    Returns
    -------
    float
        The smallest eigenvalue multiplied by 1000, serving as a penalty for
        negative eigenvalues
    """
    eigval, eigvec = np.linalg.eig(arr2mat(mc))
    return np.min(eigval) * 1000


def find_rot_axis(len_a: float, len_b: float, len_c: float) -> int:
    """
    Determine the rotation axis of an ellipsoid based on its three semi-axes

    The function identifies the axis of approximate rotational symmetry. If no
    clear symmetry is found, the longest axis is chosen as the rotation axis.

    Parameters
    ----------
    len_a : float
        Length of the first semi-axis
    len_b : float
        Length of the second semi-axis
    len_c : float
        Length of the third semi-axis

    Returns
    -------
    irot : int
        Index of the rotation axis (0 for a, 1 for b, 2 for c)
    """
    ar_list = [np.abs(len_a / len_b - 1.0), np.abs(len_b / len_a - 1.0),
               np.abs(len_b / len_c - 1.0), np.abs(len_c / len_b - 1.0),
               np.abs(len_c / len_a - 1.0), np.abs(len_a / len_c - 1.0)]
    minval = np.min(ar_list)
    if minval > 0.15:
        # no clear rotational symmetry, choose the longest axis as rotation axis
        irot = np.argmax([len_a, len_b, len_c])
    else:
        ind = np.argmin(ar_list)  # identify two axes with aspect ratio closest to 1
        if ind in [0, 1]:
            irot = 2
        elif ind in [2, 3]:
            irot = 0
        else:
            irot = 1
    return irot


def get_ln_param(data: np.ndarray) -> tuple[float, float, float]:
    """
    Compute log-normal parameters (sigma and scale) from a dataset

    This function calculates the parameters for a log-normal distribution
    by taking the logarithm of positive data points and computing the
    standard deviation and median-based scale.

    Parameters
    ----------
    data : array-like
        Input data array. Values should be non-negative.

    Returns
    -------
    sig : float
        Standard deviation of the log-transformed data
    scale : float
        Scale parameter of the log-normal distribution (exp of median)
    """
    # sig, loc, sc = lognorm.fit(sdict['eqd'])
    ind = np.nonzero(data > 1.e-5)[0]
    log_data = np.log(data[ind])
    scale = np.exp(np.median(log_data))
    sig = np.std(log_data)
    return sig, scale


def pts_in_ellips(Mcomp: Any, pts: np.ndarray) -> np.ndarray:
    """
    Check how well a set of points satisfy the equation of an ellipsoid
    (pts - ctr)^T M (pts - ctr) = 1

    Parameters
    ----------
    Mcomp : array-like, shape (6,)
        Components of a symmetric matrix representing the ellipsoid.
    pts : array-like, shape (N, 3)
        Coordinates of points to be tested.

    Returns
    -------
    score : float
        Average deviation of points from the ellipsoid equation. Lower values
        indicate points are closer to lying on the ellipsoid surface.
    """
    if Mcomp.shape != (6,):
        raise ValueError(f'Matrix components must be given as array with shape (6,), not {Mcomp.shape}')
    ctr = np.average(pts, axis=0)
    pcent = pts - ctr[np.newaxis, :]
    score = 0.
    for x in pcent:
        mp = np.matmul(arr2mat(Mcomp), x)
        score += np.abs(np.dot(x, mp) - 1.0)
    return score / len(pts)


def get_diameter(pts: np.ndarray) -> np.ndarray:
    """
    Estimate the largest diameter of a set of points along Cartesian axes

    Parameters
    ----------
    pts : ndarray, shape (N, dim)
        Point set in dim dimensions

    Returns
    -------
    diameter : ndarray, shape (dim,)
        Vector connecting the two points with the largest separation along
        the axis of maximum extent
    """
    ind0 = np.argmin(pts, axis=0)  # index of point with lowest coordinate for each Cartesian axis
    ind1 = np.argmax(pts, axis=0)  # index of point with highest coordinate for each Cartesian axis
    v_min = np.array([pts[i, j] for j, i in enumerate(ind0)])  # min. value for each Cartesian axis
    v_max = np.array([pts[i, j] for j, i in enumerate(ind1)])  # max. value for each Cartesian axis
    ind_d = np.argmax(v_max - v_min)  # Cartesian axis along which largest distance occurs
    return pts[ind1[ind_d], :] - pts[ind0[ind_d], :]

def project_pts(pts: np.ndarray, ctr: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """
    Project points to a plane defined by a center point and a normal vector

    Parameters
    ----------
    pts : ndarray, shape (N, dim)
        Point set in dim dimensions
    ctr : ndarray, shape (dim,)
        Center point of the projection plane
    axis : ndarray, shape (dim,)
        Unit vector normal to the plane

    Returns
    -------
    ppt : ndarray, shape (N, dim)
        Points projected onto the plane
    """
    dvec = pts - ctr[None, :]  # distance vector b/w points and center point
    pdist = np.array([np.dot(axis, v) for v in dvec])
    ppt = np.zeros(pts.shape)
    for i, p in enumerate(dvec):
        ppt[i, :] = p - pdist[i] * axis
    return ppt

def _fit_ellipse_direct(x, y):
    """
    Fit an ellipse directly in normalized coordinates using Fitzgibbon 1999 method

    Fits the conic:
        A x^2 + B x y + C y^2 + D x + E y + F = 0
    with the ellipse constraint: 4*A*C - B^2 > 0

    Parameters
    ----------
    x : ndarray, shape (N,)
        x-coordinates of points
    y : ndarray, shape (N,)
        y-coordinates of points

    Returns
    -------
    params : ndarray, shape (6,)
        Ellipse parameters (A, B, C, D, E, F) in normalized coordinates,
        scaled so that F = 1
    """
    x = x[:, None]
    y = y[:, None]
    Dm = np.hstack([x*x, x*y, y*y, x, y, np.ones_like(x)])
    S = Dm.T @ Dm
    Cc = np.zeros((6,6))
    Cc[0,2] = Cc[2,0] = 2
    Cc[1,1] = -1
    try:
        Sinv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        Sinv = np.linalg.pinv(S)
    M = Sinv @ Cc
    eigvals, eigvecs = np.linalg.eig(M)
    # take  EV with 4AC - B^2 > 0
    cand = None
    for k in range(eigvecs.shape[1]):
        a = np.real(eigvecs[:, k])
        A,B,C,D,E,F = a
        if 4*A*C - B*B > 0:
            cand = a
            break
    if cand is None:
        raise RuntimeError("No elliptical fit was found.")
    # scale to meaningful value
    return cand / cand[-1]

def _params_to_conic3(A,B,C,D,E,F):
    """
    Convert ellipse/conic parameters to a 3x3 homogeneous coordinate matrix

    Parameters
    ----------
    A, B, C, D, E, F : float
        Parameters of the conic equation
        A x^2 + B x y + C y^2 + D x + E y + F = 0

    Returns
    -------
    conic_mat : ndarray, shape (3, 3)
        3x3 conic matrix in homogeneous coordinates
    """
    # 3x3 conic matrix in homogeneous coords
    return np.array([
        [A,  B/2, D/2],
        [B/2, C,  E/2],
        [D/2, E/2, F ]
    ], dtype=float)

def _conic3_to_params(K):
    """
    Convert a 3x3 homogeneous conic matrix to conic parameters

    Parameters
    ----------
    K : ndarray, shape (3,3)
        3x3 conic matrix in homogeneous coordinates

    Returns
    -------
    A, B, C, D, E, F : float
        Parameters of the conic equation
        A x^2 + B x y + C y^2 + D x + E y + F = 0
    """
    A = K[0,0]; B = 2*K[0,1]; C = K[1,1]
    D = 2*K[0,2]; E = 2*K[1,2]; F = K[2,2]
    return A,B,C,D,E,F

def _transform_conic3(K_prime, mu, scale):
    """
    Transform a conic matrix from normalized coordinates back to original coordinates

    The conic in normalized coordinates K' corresponds to points
    x' = (x - mu) / scale. In homogeneous coordinates, the original conic
    matrix K is obtained by an affine transformation:
        K = T^{-T} @ K' @ T^{-1}
    where
        T = [[sx, 0,  mu_x],
             [0,  sy, mu_y],
             [0,  0,  1  ]]

    Parameters
    ----------
    K_prime : (3,3) ndarray
        Conic matrix in normalized coordinates.
    mu : array-like, shape (2,)
        Translation vector (mu_x, mu_y) used in normalization.
    scale : array-like, shape (2,)
        Scaling factors (sx, sy) used in normalization.

    Returns
    -------
    K : (3,3) ndarray
        Conic matrix in original coordinates
    """
    sx, sy = float(scale[0]), float(scale[1])
    mx, my = float(mu[0]),   float(mu[1])
    T = np.array([[sx, 0.0, mx],
                  [0.0, sy, my],
                  [0.0, 0.0, 1.0]])
    Ti = np.linalg.inv(T)
    return Ti.T @ K_prime @ Ti

def _conic3_to_geometric(K):
    """
    Convert a 3x3 conic matrix to geometric ellipse parameters

    Extracts the ellipse center, principal directions, and semi-axes from
    a 3x3 conic matrix K. Ellipse validity requires Q (top-left 2x2) to be
    positive definite and the value at the center F_c < 0.

    Parameters
    ----------
    K : (3,3) ndarray
        Conic matrix in homogeneous coordinates

    Returns
    -------
    a : float
        Semi-major axis length
    b : float
        Semi-minor axis length
    u_major : (2,) ndarray
        Unit vector along the major axis
    u_minor : (2,) ndarray
        Unit vector along the minor axis
    """
    Q = K[:2,:2]
    q = K[:2,2]
    F = K[2,2]

    # Numerical stability: if Q neg. definite, invert everything
    w, V = np.linalg.eigh(Q)
    if w[0] < 0 and w[1] < 0:
        K = -K
        Q = -Q; q = -q; F = -F
        w, V = np.linalg.eigh(Q)
    # Centre from Q c = -q
    try:
        c = -np.linalg.solve(Q, q)
    except np.linalg.LinAlgError:
        raise RuntimeError("Ellipsis centre not determined (Q is singular).")
    # value at centre: F_c = c^T Q c + 2 q^T c + F  (= f(c))
    F_c = float(c.T @ Q @ c + 2.0 * q.T @ c + F)

    # check ellipticality
    if not (w[0] > 0 and w[1] > 0 and F_c < 0):
        raise RuntimeError("No valid ellipsis parameters found.")
    # semi-axes (a >= b): a = sqrt(-F_c / λ_min), b = sqrt(-F_c / λ_max)
    order = np.argsort(w)          # increasing
    lam = w[order]
    V = V[:, order]                # cols = unit vect. to lam
    a = np.sqrt(-F_c / lam[0])
    b = np.sqrt(-F_c / lam[1])
    # assert a >= b
    if b < 0.01*a:
        raise RuntimeError(f'Aspect ratio too high: axes {a}, {b}')
    # Principal directions as unit vectors (columns)
    u_major = V[:, 0] / np.linalg.norm(V[:, 0])  # Richtung zu λ_min -> große Halbachse
    u_minor = V[:, 1] / np.linalg.norm(V[:, 1])
    return a, b, u_major, u_minor


def get_grain_geom(
    points: np.ndarray,
    method: str = 'raw',
    two_dim: bool = False) -> dict[str, Any]:
    """
    Fit an ellipse to the 2D convex hull of grain pixels

    Depending on the chosen method, the ellipse can be obtained from
    direct fitting, PCA, or a rectangular bounding box. Currently,
    3D grains are not supported.

    Parameters
    ----------
    points : (N, 2) ndarray
        Coordinates of points on the grain hull
    method : str, default='raw'
        Method to obtain ellipse parameters:
        - 'raw': rectangular bounding box
        - 'pca': principal component analysis
        - 'ell', 'ellipsis', 'e': direct ellipse fitting
    two_dim : bool, default=False
        If True, process as 2D data; 3D is not yet implemented

    Returns
    -------
    ea : float
        Semi-major axis length (a >= b)
    eb : float
        Semi-minor axis length
    va : (2,) ndarray
        Unit vector along the major axis
    vb : (2,) ndarray
        Unit vector along the minor axis
    """
    if not two_dim:
        raise ModuleNotFoundError('Method "get_grain_geom" not implemented in 3D yet.')
    if len(points) < 5:
        if not method.lower() in ['r', 'raw']:
            logging.info('Too few points on grain hull, fallback to method "raw".')
        method = 'raw'
    if method.lower() in ['e', 'ell', 'ellipsis']:
        try:
            # get grain geometry by fitting an ellipsis to points on hull
            mu = points.mean(axis=0)
            sc = points.std(axis=0)
            sc[sc == 0] = 1.0
            Qn = (points - mu) / sc
            A,B,C,D,E,F = _fit_ellipse_direct(Qn[:,0], Qn[:,1])
            Kp = _params_to_conic3(A,B,C,D,E,F)
            K = _transform_conic3(Kp, mu, sc)
            ea, eb, va, vb = _conic3_to_geometric(K)
        except Exception as e:
            logging.info(f'Fallback to method "raw" due to exception {e}.')
            ea, eb, va, vb = bbox(points, return_vector=True, two_dim=two_dim)

    elif method.lower() == 'pca':
        # perform principal component analysis to points on hull
        Y = points - points.mean(axis=0)
        C = (Y.T @ Y) / (len(points) - 1)
        vals, vecs = np.linalg.eigh(C)  # for symmetric matrices
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        scales = np.sqrt(np.maximum(vals, 0.0))
        ea = scales[0]
        eb = scales[1]
        va = vecs[0, :]
        vb = vecs[1, :]

    elif method.lower() in ['r', 'raw']:
        # get rectangular bounding box of points on hull
        ea, eb, va, vb = bbox(points, return_vector=True, two_dim=two_dim)
    else:
        raise ValueError(f'Method "{method}" not implemented in "get_grain_geom" yet.')
    return ea, eb, va, vb


def bbox(
    pts: np.ndarray,
    return_vector: bool = False,
    two_dim: bool = False) -> Any:
    """
    Approximate the smallest rectangular cuboid around points of a grain

    The function computes the principal axes and lengths of a cuboid
    that encloses the grain, allowing analysis of prolate (aspect ratio > 1)
    and oblate (aspect ratio < 1) particles. For 2D points, only two axes are returned.

    Parameters
    ----------
    pts : (N, dim) ndarray
        Coordinates of points representing the grain
    return_vector : bool, default=False
        If True, return the unit vectors along each principal axis
    two_dim : bool, default=False
        If True, treat points as 2D; otherwise, treat as 3D

    Returns
    -------
    If two_dim is True:
        len_a : float
            Semi-major axis length
        len_b : float
            Semi-minor axis length
        ax_a : (dim,) ndarray, optional
            Unit vector along major axis (only if return_vector=True)
        ax_b : (dim,) ndarray, optional
            Unit vector along minor axis (only if return_vector=True)
    If two_dim is False:
        len_a : float
            Semi-major axis length
        len_b : float
            Semi-intermediate axis length
        len_c : float
            Semi-minor axis length
        ax_a : (3,) ndarray, optional
            Unit vector along major axis (only if return_vector=True)
        ax_b : (3,) ndarray, optional
            Unit vector along intermediate axis (only if return_vector=True)
        ax_c : (3,) ndarray, optional
            Unit vector along minor axis (only if return_vector=True)
    """
    # Approximate smallest rectangular cuboid around points of grains
    # to analyse prolate (aspect ratio > 1) and oblate (a.r. < 1) particles correctly
    dia = get_diameter(pts)  # approx. of largest diameter of grain
    ctr = np.mean(pts, axis=0)  # approx. center of grain
    len_a = np.linalg.norm(dia)  # length of largest side
    if len_a < 1.e-3:
        logging.warning(f'Very small grain at {ctr} with max. diameter = {len_a}')
        if len_a < 1.e-8:
            raise ValueError(f'Grain of almost zero dimension at {ctr} with max. diameter = {len_a}')
    ax_a = dia / len_a  # unit vector along longest side
    ppt = project_pts(pts, ctr, ax_a)  # project points onto central plane normal to diameter
    trans1 = get_diameter(ppt)  # largest side transversal to long axis
    len_b = np.linalg.norm(trans1)  # length of second-largest side
    ax_b = trans1 / len_b  # unit vector of second axis (normal to diameter)
    if two_dim:
        if return_vector:
            return 0.5 * len_a, 0.5 * len_b, ax_a, ax_b
        else:
            return 0.5 * len_a, 0.5 * len_b
    ax_c = np.cross(ax_a, ax_b)  # calculate third orthogonal axes of rectangular cuboid
    lpt = project_pts(ppt, np.zeros(3), ax_b)  # project points on third axis
    pdist = np.array([np.dot(ax_c, v) for v in lpt])  # calculate distance of points on third axis
    len_c = np.max(pdist) - np.min(pdist)  # get length of shortest side
    if return_vector:
        return 0.5*len_a, 0.5*len_b, 0.5*len_c, ax_a, ax_b, ax_c
    else:
        return 0.5*len_a, 0.5*len_b, 0.5*len_c


def calc_stats_dict(a: Any, b: Any, c: Any, eqd: Any) -> dict[str, Any]:
    """
    Calculate statistical descriptors of grain semi-axes and equivalent diameters

    Computes log-normal parameters, identifies the rotation axis, and calculates aspect ratios
    for a set of grain semi-axes and equivalent diameters.

    Parameters
    ----------
    a : ndarray
        Array of semi-axis a lengths
    b : ndarray
        Array of semi-axis b lengths
    c : ndarray
        Array of semi-axis c lengths
    eqd : ndarray
        Array of equivalent diameters

    Returns
    -------
    sd : dict
        Dictionary containing sorted semi-axes, equivalent diameters, their log-normal
        parameters (sigma and scale), rotation axis index, aspect ratios, and related statistics
    """
    arr_a = np.sort(a)
    arr_b = np.sort(b)
    arr_c = np.sort(c)
    arr_eqd = np.sort(eqd)
    a_sig, a_sc = get_ln_param(arr_a)
    b_sig, b_sc = get_ln_param(arr_b)
    c_sig, c_sc = get_ln_param(arr_c)
    e_sig, e_sc = get_ln_param(arr_eqd)
    irot = find_rot_axis(a_sc, b_sc, c_sc)
    if irot == 0:
        arr_ar = 2.0 * np.divide(arr_a, (arr_b + arr_c))
        ar_sc = 2.0 * a_sc / (b_sc + c_sc)
    elif irot == 1:
        arr_ar = 2.0 * np.divide(arr_b, (arr_a + arr_c))
        ar_sc = 2.0 * b_sc / (a_sc + c_sc)
    elif irot == 2:
        arr_ar = 2.0 * np.divide(arr_c, (arr_b + arr_a))
        ar_sc = 2.0 * c_sc / (b_sc + a_sc)
    else:
        logging.error(f'Wrong index of rotation axis: irot = {irot}')
        arr_ar = -1.
        ar_sc = -1.
    # print(f'  ***   AR Median: {np.median(arr_ar)}, {ar_sc}', irot)
    sd = {
        'a': arr_a,
        'b': arr_b,
        'c': arr_c,
        'eqd': arr_eqd,
        'a_sig': a_sig,
        'b_sig': b_sig,
        'c_sig': c_sig,
        'eqd_sig': e_sig,
        'a_scale': a_sc,
        'b_scale': b_sc,
        'c_scale': c_sc,
        'eqd_scale': e_sc,
        'ind_rot': irot,
        'ar': np.sort(arr_ar),
        'ar_scale': ar_sc,
        'ar_sig': np.std(arr_ar)
    }
    return sd


def get_stats_part(part, iphase=None, ax_max=None,
                   minval=1.e-5, show_plot=True,
                   verbose=False, save_files=False):
    """
    Extract statistics of particles and optionally their inner structures

    Fits a 3D ellipsoid to each particle or its inner structure, calculates
    semi-axes, equivalent diameters, and statistical descriptors of the microstructure.

    Parameters
    ----------
    part : list
        List of particle objects, each with attributes `a`, `b`, `c` or `inner.points`
    iphase : int, optional
        Phase number to restrict analysis to, default is None (all phases)
    ax_max : float, optional
        Maximum allowed semi-axis, used to adjust minval for numerical stability
    minval : float, optional
        Minimum allowed eigenvalue for positive-definiteness, default 1.e-5
    show_plot : bool, optional
        Whether to display plots of the statistics, default True
    verbose : bool, optional
        If True, print detailed information during processing, default False
    save_files : bool, optional
        If True, save plots as files, default False

    Returns
    -------
    part_stats_dict : dict
        Dictionary containing semi-axes, equivalent diameters, log-normal parameters,
        rotation axis index, aspect ratios, and related statistics
    """
    if ax_max is not None:
        minval = max(minval, 1. / ax_max ** 2)
    cons = ({'type': 'ineq', 'fun': con_fun})  # constraints for minimization
    opt = {'maxiter': 200}  # options for minimization
    mc = np.array([1., 1., 1., 0., 0., 0.])  # start value of matrix for minimization
    arr_a = []
    arr_b = []
    arr_c = []
    arr_eqd = []
    for pc in part:
        # decide if phase-specific analysis is performed
        if iphase is not None and iphase != pc.phasenum:
            continue
        if pc.inner is not None:
            pts = pc.inner.points
            rdict = minimize(pts_in_ellips, x0=mc, args=(pts,), method='SLSQP',
                             constraints=cons, options=opt)
            if not rdict['success']:
                if verbose:
                    print(f'Optimization failed for particle {pc.id}')
                    print(rdict['message'])
                continue
            eval, evec = np.linalg.eig(arr2mat(rdict['x']))
            if any(eval <= minval):
                if verbose:
                    print(f'Matrix for particle {pc.id} not positive definite or semi-axes too large. '
                          f'Eigenvalues: {eval}')
                continue
            if verbose:
                print(f'Optimization succeeded for particle {pc.id} after {rdict["nit"]} iterations.')
                print(f'Eigenvalues: {eval}')
                print(f'Eigenvectors: {evec}')
            # Semi-axes of ellipsoid
            ea = 1. / np.sqrt(eval[0])
            eb = 1. / np.sqrt(eval[1])
            ec = 1. / np.sqrt(eval[2])
            eqd = 2.0 * (ea * eb * ec) ** (1.0 / 3.0)
            arr_a.append(ea)
            arr_b.append(eb)
            arr_c.append(ec)
            arr_eqd.append(eqd)
        else:
            eqd = 2.0 * (pc.a * pc.b * pc.c) ** (1.0 / 3.0)
            arr_a.append(pc.a)
            arr_b.append(pc.b)
            arr_c.append(pc.c)
            arr_eqd.append(eqd)

    # calculate statistical parameters
    part_stats_dict = calc_stats_dict(arr_a, arr_b, arr_c, arr_eqd)
    if verbose:
        print('\n--------------------------------------------------')
        print('Statistical microstructure parameters of particles')
        print('--------------------------------------------------')
        print('Median lengths of semi-axes of fitted ellipsoids in micron')
        print(f'a: {part_stats_dict["a_scale"]:.3f}, b: {part_stats_dict["b_scale"]:.3f}, '
              f'c: {part_stats_dict["c_scale"]:.3f}')
        av_std = np.mean([part_stats_dict['a_sig'], part_stats_dict['b_sig'], part_stats_dict['c_sig']])
        print(f'Average standard deviation of semi-axes: {av_std:.4f}')
        print('\nAssuming rotational symmetry in grains')
        print(f'Rotational axis: {part_stats_dict["ind_rot"]}')
        print(f'Median aspect ratio: {part_stats_dict["ar_scale"]:.3f}')
        print('\nGrain size')
        print(f'Median equivalent grain diameter: {part_stats_dict["eqd_scale"]:.3f} micron')
        print(f'Standard deviation of equivalent grain diameter: {part_stats_dict["eqd_sig"]:.4f}')
        print('--------------------------------------------------------')
    if show_plot:
        if part[0].inner is None:
            title = 'Particle statistics'
        else:
            title = 'Statistics of inner particle structures'
        if iphase is not None:
            title += f' (phase {iphase})'
        plot_stats_dict(part_stats_dict, title=title, save_files=save_files)

    return part_stats_dict


def get_stats_vox(mesh, iphase=None, ax_max=None,
                  minval=1.e-5, show_plot=True,
                  verbose=False, save_files=False):
    """
    Extract statistics of the microstructure from voxels

    Analyses nodes at grain boundaries, constructs a rectangular bounding box,
    and calculates semi-axes, equivalent diameters, and statistical descriptors.

    Parameters
    ----------
    mesh : object
        Mesh object containing grain and voxel information
    iphase : int, optional
        Phase number to restrict analysis to, default is None (all phases)
    ax_max : float, optional
        Maximum allowed semi-axis, used to adjust minval for numerical stability
    minval : float, optional
        Minimum allowed eigenvalue for positive-definiteness, default 1.e-5
    show_plot : bool, optional
        Whether to display plots of the statistics, default True
    verbose : bool, optional
        If True, print detailed information during processing, default False
    save_files : bool, optional
        If True, save plots as files, default False

    Returns
    -------
    vox_stats_dict : dict
        Dictionary containing semi-axes, equivalent diameters, log-normal parameters,
        rotation axis index, aspect ratios, and related statistics
    """
    gfac = 3.0 / (4.0 * np.pi)
    arr_a = []
    arr_b = []
    arr_c = []
    arr_eqd = []
    for igr, vlist in mesh.grain_dict.items():
        if igr == 0:
            continue  # The matrix region is not a crystallographic grain.
        # decide if phase-specific analysis is performed
        if iphase is not None and iphase != mesh.grain_phase_dict[igr]:
            continue
        nodes = set()
        for iv in vlist:
            nodes.update(mesh.voxel_dict[iv])
        ind = np.array(list(nodes), dtype=int) - 1
        pts_all = mesh.nodes[ind, :]
        hull = ConvexHull(pts_all)
        eqd = 2.0 * (gfac * hull.volume) ** (1.0 / 3.0)
        pts = hull.points[hull.vertices]  # outer nodes of grain no. igr
        # find bounding box to hull points
        ea, eb, ec = bbox(pts)
        """
        if ax_max is not None:
            minval = max(minval, 1. / ax_max ** 2)
        cons = ({'type': 'ineq', 'fun': con_fun})  # constraints for minimization
        opt = {'maxiter': 200}  # options for minimization
        mc = np.array([1., 1., 1., 0., 0., 0.])  # start value of matrix for minimization
        # find best fitting ellipsoid to points
        rdict = minimize(pts_in_ellips, x0=mc, args=(pts,), method='SLSQP',
                         constraints=cons, options=opt)
        if not rdict['success']:
            if verbose:
                print(f'Optimization failed for grain {igr}')
                print(rdict['message'])
            continue
        eval, evec = np.linalg.eig(arr2mat(rdict['x']))
        if any(eval <= minval):
            if verbose:
                print(f'Matrix for grain {igr} not positive definite or semi-axes too large. '
                      f'Eigenvalues: {eval}')
            continue
        if verbose:
            print(f'Optimization succeeded for grain {igr} after {rdict["nit"]} iterations.')
            print(f'Eigenvalues: {eval}')
            print(f'Eigenvectors: {evec}')
        # Semi-axes of ellipsoid
        ea = 1. / np.sqrt(eval[0])
        eb = 1. / np.sqrt(eval[1])
        ec = 1. / np.sqrt(eval[2])"""

        """# Plot points on hull with fitted ellipsoid -- only for debugging
        import matplotlib.pyplot as plt
        # Points on the outer surface of optimal ellipsoid
        nang = 100
        col = [0.7, 0.7, 0.7, 0.5]
        ctr = np.average(pts, axis=0)
        u = np.linspace(0, 2 * np.pi, nang)
        v = np.linspace(0, np.pi, nang)

        # Cartesian coordinates that correspond to the spherical angles:
        xval = ea * np.outer(np.cos(u), np.sin(v))
        yval = eb * np.outer(np.sin(u), np.sin(v))
        zval = ec * np.outer(np.ones_like(u), np.cos(v))

        # combine the three 2D arrays element wise
        surf_pts = np.stack(
            (xval.ravel(), yval.ravel(), zval.ravel()), axis=1)
        surf_pts = surf_pts.dot(evec.transpose())  # rotate to eigenvector frame
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        x = (surf_pts[:, 0] + ctr[None, 0]).reshape((100, 100))
        y = (surf_pts[:, 1] + ctr[None, 1]).reshape((100, 100))
        z = (surf_pts[:, 2] + ctr[None, 2]).reshape((100, 100))
        ax.plot_surface(x, y, z, rstride=4, cstride=4, color=col, linewidth=0)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], marker='o')
        plt.show()"""
        arr_a.append(ea)
        arr_b.append(eb)
        arr_c.append(ec)
        arr_eqd.append(eqd)
    # calculate and print statistical parameters
    vox_stats_dict = calc_stats_dict(arr_a, arr_b, arr_c, arr_eqd)
    if verbose:
        print('\n--------------------------------------------------------')
        print('Statistical microstructure parameters in voxel structure')
        print('--------------------------------------------------------')
        print('Median lengths of semi-axes in micron')
        print(f'a: {vox_stats_dict["a_scale"]:.3f}, b: {vox_stats_dict["b_scale"]:.3f}, '
              f'c: {vox_stats_dict["c_scale"]:.3f}')
        av_std = np.mean([vox_stats_dict['a_sig'], vox_stats_dict['b_sig'], vox_stats_dict['c_sig']])
        print(f'Average standard deviation of semi-axes: {av_std:.4f}')
        print('\nAssuming rotational symmetry in grains')
        print(f'Rotational axis: {vox_stats_dict["ind_rot"]}')
        print(f'Median aspect ratio: {vox_stats_dict["ar_scale"]:.3f}')
        print('\nGrain size')
        print(f'Median equivalent grain diameter: {vox_stats_dict["eqd_scale"]:.3f} micron')
        print(f'Standard deviation of equivalent grain diameter: {vox_stats_dict["eqd_sig"]:.4f}')
        print('--------------------------------------------------------')
    if show_plot:
        if iphase is None:
            title = 'Statistics of voxel structure'
        else:
            title = f'Statistics of voxel structure (phase {iphase})'
        plot_stats_dict(vox_stats_dict, title=title, save_files=save_files)

    return vox_stats_dict


def get_stats_poly(grains, iphase=None, ax_max=None,
                   phase_dict=None,
                   minval=1.e-5, show_plot=True,
                   verbose=False, save_files=False):
    """
    Extract statistics about the microstructure from polyhedral grains

    APD grains use volume-integrated moment-equivalent semi-axes and actual
    volume-equivalent diameters, independent of boundary point sampling. Older
    point-only inputs use an ellipsoid fit. Periodic APD moments describe the
    fragments in the fundamental box, without unwrapping.

    Parameters
    ----------
    grains : dict
        Grain records with APD 'SemiAxes', 'eqDia', and 'Phase', or legacy 'Points'.
    iphase : int, optional
        Phase number to restrict analysis to, default is None (all phases)
    phase_dict : dict, optional
        Dictionary mapping grain ID to phase number, required if iphase is provided
    ax_max : float, optional
        Maximum allowed semi-axis, used to adjust minval for numerical stability
    minval : float, optional
        Minimum allowed eigenvalue for positive-definiteness, default 1.e-5
    show_plot : bool, optional
        Whether to display plots of the statistics, default True
    verbose : bool, optional
        If True, print detailed information during processing, default False
    save_files : bool, optional
        If True, save plots as files, default False

    Returns
    -------
    poly_stats_dict : dict
        Dictionary containing semi-axes, equivalent diameters, log-normal parameters,
        rotation axis index, aspect ratios, and related statistics
    """
    if ax_max is not None:
        minval = max(minval, 1. / ax_max ** 2)
    cons = ({'type': 'ineq', 'fun': con_fun})  # constraints for minimization
    opt = {'maxiter': 200}  # options for minimization
    mc = np.array([1., 1., 1., 0., 0., 0.])  # start value of matrix for minimization
    arr_a = []
    arr_b = []
    arr_c = []
    arr_eqd = []
    for gid, pc in grains.items():
        # decide if phase-specific analysis is performed
        phase = pc.get('Phase') if phase_dict is None else phase_dict[gid]
        if iphase is not None and iphase != phase:
            continue
        if 'SemiAxes' in pc:
            ea, eb, ec = pc['SemiAxes']
            arr_a.append(ea)
            arr_b.append(eb)
            arr_c.append(ec)
            arr_eqd.append(pc['eqDia'])
            continue
        pts = pc['Points']
        rdict = minimize(pts_in_ellips, x0=mc, args=(pts,), method='SLSQP',
                         constraints=cons, options=opt)
        if not rdict['success']:
            if verbose:
                print(f'Optimization failed for particle {gid}')
                print(rdict['message'])
            continue
        eval, evec = np.linalg.eig(arr2mat(rdict['x']))
        if any(eval <= minval):
            if verbose:
                print(f'Matrix for particle {gid} not positive definite or semi-axes too large. '
                      f'Eigenvalues: {eval}')
            continue
        if verbose:
            print(f'Optimization succeeded for particle {gid} after {rdict["nit"]} iterations.')
            print(f'Eigenvalues: {eval}')
            print(f'Eigenvectors: {evec}')
        # Semi-axes of ellipsoid
        ea = 1. / np.sqrt(eval[0])
        eb = 1. / np.sqrt(eval[1])
        ec = 1. / np.sqrt(eval[2])
        eqd = 2.0 * (ea * eb * ec) ** (1.0 / 3.0)
        arr_a.append(ea)
        arr_b.append(eb)
        arr_c.append(ec)
        arr_eqd.append(eqd)

    # calculate statistical parameters
    poly_stats_dict = calc_stats_dict(arr_a, arr_b, arr_c, arr_eqd)
    if verbose:
        print('\n----------------------------------------------------------')
        print('Statistical microstructure parameters of polyhedral grains')
        print('----------------------------------------------------------')
        print('Median lengths of semi-axes of fitted ellipsoids in micron')
        print(f'a: {poly_stats_dict["a_scale"]:.3f}, b: {poly_stats_dict["b_scale"]:.3f}, '
              f'c: {poly_stats_dict["c_scale"]:.3f}')
        av_std = np.mean([poly_stats_dict['a_sig'], poly_stats_dict['b_sig'], poly_stats_dict['c_sig']])
        print(f'Average standard deviation of semi-axes: {av_std:.4f}')
        print('\nAssuming rotational symmetry in grains')
        print(f'Rotational axis: {poly_stats_dict["ind_rot"]}')
        print(f'Median aspect ratio: {poly_stats_dict["ar_scale"]:.3f}')
        print('\nGrain size')
        print(f'Median equivalent grain diameter: {poly_stats_dict["eqd_scale"]:.3f} micron')
        print(f'Standard deviation of equivalent grain diameter: {poly_stats_dict["eqd_sig"]:.4f}')
        print('--------------------------------------------------------')
    if show_plot:
        if iphase is None:
            title = 'Statistics of polyhedral grains'
        else:
            title = f'Statistics of polyhedral grains (phase {iphase})'
        plot_stats_dict(poly_stats_dict, title=title, save_files=save_files)

    return poly_stats_dict


def update_grid(
        json_path: Union[str, Path],
        snapshot_index: int = -1,
        spacing_sigfig: int = 1,)  -> Tuple[List[float], List[float], List[int], np.ndarray]:
    """
    Update grid size, spacing, and voxel counts based on the average deformation
    gradient of a selected snapshot in a microstructure time series.

    The function assumes that all length-related quantities are expressed in the
    unit specified by ``units["Length"]`` in the JSON file. If the unit is ``"m"``,
    values are used directly without conversion. Other units are currently not
    supported and will raise an error.

    The average deformation gradient is computed from voxel-level data and returned
    as a numeric NumPy array. Any rounding applied to the deformation gradient is
    for printing only and does not modify the returned values unless explicitly
    rounded in code.

    Parameters
    ----------
    json_path : str or pathlib.Path
        Path to the JSON file containing the microstructure time series.
    snapshot_index : int, optional
        Index of the target snapshot used to compute the deformation.
        Defaults to -1 (last snapshot).
    spacing_sigfig : int, optional
        Number of significant figures used when rounding the uniform grid spacing.
        Default is 1.

    Returns
    -------
    grid_size_new : list of float
        Updated physical grid size (same length unit as the input JSON).
    grid_spacing_new : list of float
        Updated uniform grid spacing (same length unit as the input JSON).
    voxel_counts_new : list of int
        Updated number of voxels along each spatial direction.
    F_avg : numpy.ndarray, shape (3, 3)
        Average deformation gradient of the selected snapshot. This array is
        returned as numeric data with full floating-point precision; any reduced
        precision shown in printed output is for display only.

    Raises
    ------
    ValueError
        If ``units["Length"]`` is not ``"m"``.
    """


    def round_to_sigfig(x: float, sigfig: int) -> float:
        """Round a scalar to a given number of significant figures using NumPy.

        Parameters
        ----------
        x : float
            Value to round.
        sigfig : int
            Number of significant digits to retain.

        Returns
        -------
        float
            Number rounded to the selected precision.
        """
        if x == 0.0:
            return 0.0
        exp = np.floor(np.log10(np.abs(x)))
        scale = 10.0 ** (sigfig - 1 - exp)
        return np.round(x * scale) / scale

    def fmt(x, sigfig=3):
        """Format a scalar using significant digits.

        Parameters
        ----------
        x : float
            Number to format.
        sigfig : int, optional
            Number of significant digits to retain.

        Returns
        -------
        str
            Compact decimal representation.
        """
        return f"{x:.{sigfig}g}"

    def fmt_list(arr, sigfig=3):
        """Format a numeric sequence for reporting.

        Parameters
        ----------
        arr : array_like
            Values to format in order.
        sigfig : int, optional
            Number of significant digits to retain.

        Returns
        -------
        str
            Bracketed list of formatted values.
        """
        return "[" + ", ".join(fmt(x, sigfig) for x in arr) + "]"

    # --------------------------------------------------
    # Load JSON
    # --------------------------------------------------
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    # --------------------------------------------------
    # Unit check (no conversion)
    # --------------------------------------------------
    length_unit = data["units"]["Length"]
    if length_unit != "m":
        raise ValueError(
            f'Unsupported Length unit "{length_unit}". '
            'This function currently assumes SI units ("m").'
        )

    micro = data["microstructure"]
    snap0 = micro[0]
    snapT = micro[snapshot_index]

    idx0, t0 = 0, snap0.get("time", None)
    idxT = snapshot_index if snapshot_index >= 0 else len(micro) + snapshot_index
    tT = snapT.get("time", None)

    # --------------------------------------------------
    # Old grid (already in meters)
    # --------------------------------------------------
    g0 = snap0["grid"]
    size_old = np.asarray(g0["grid_size"], dtype=float)
    spacing_old = np.asarray(g0["grid_spacing"], dtype=float)
    cells_old = np.rint(size_old / spacing_old).astype(int)

    # --------------------------------------------------
    # Average deformation gradient (unitless)
    # --------------------------------------------------
    F_all = np.asarray(
        [v["deformation_gradient"] for v in snapT["voxels"]],
        dtype=float,
    )
    F_avg = np.average(F_all, axis=0)

    # --------------------------------------------------
    # DAMASK-style voxel count update
    # --------------------------------------------------
    cells = cells_old.astype(float)
    proposed = F_avg @ cells
    proposed = np.maximum(np.abs(proposed), 1e-12)

    scale = np.max(cells / proposed)
    cells_new = np.rint(proposed * scale).astype(int)
    cells_new = np.maximum(cells_new, 1)

    # --------------------------------------------------
    # New size and uniform spacing (still meters)
    # --------------------------------------------------
    size_new = F_avg @ size_old
    spacing_new = size_new / cells_new

    spacing_uniform_raw = np.min(spacing_new)
    spacing_uniform = round_to_sigfig(spacing_uniform_raw, spacing_sigfig)
    spacing_uniform = float(spacing_uniform)

    grid_size_new = (cells_new * spacing_uniform).tolist()
    grid_spacing_new = [spacing_uniform] * 3
    voxel_counts_new = cells_new.tolist()

    # --------------------------------------------------
    # Pretty printing
    # --------------------------------------------------
    print("\n" + "=" * 72)
    print("GRID UPDATE SUMMARY")
    print("=" * 72)

    print("\nSnapshots used:")
    print(f"  • Snapshot 0      : index = {idx0}, time = {t0}")
    print(f"  • Target snapshot : index = {idxT}, time = {tT}")

    print(f"\nLength unit: {length_unit}")

    print("\nGrid comparison (old → new):")
    print("-" * 72)
    print(f"{'Quantity':<18} {'Old':<24} {'New':<24}")
    print("-" * 72)
    print(
        f"{'Grid size [m]':<18} "
        f"{fmt_list(size_old)} → {fmt_list(grid_size_new)}")
    print(
        f"{'Grid spacing [m]':<18} "
        f"{fmt_list(spacing_old)} → {fmt_list(grid_spacing_new)}"
    )
    print(f"{'Voxel counts':<18} {cells_old.tolist()} → {voxel_counts_new}")
    print("-" * 72)

    print("\nAverage deformation gradient F_avg:")
    print(np.array2string(F_avg, precision=4, suppress_small=True))

    print("=" * 72 + "\n")

    return grid_size_new, grid_spacing_new, voxel_counts_new, F_avg


def regrid(
        json_path: Union[str, Path],
        F_average: np.ndarray,
        new_grid_cell: List[int],
        *,
        snapshot_index: int = -1,
        spacing_sigfig: int = 1,
        verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a voxel-index remapping from a deformed periodic box to a new regular grid.

    The reference box (old grid size/spacing) is taken from snapshot 0 in the JSON.
    A periodic "search box" is constructed from the provided average deformation
    gradient, then each new-grid cell center is mapped to the nearest voxel centroid
    of the target snapshot under periodic boundary conditions.

    Parameters
    ----------
    json_path : str or pathlib.Path
        Path to the JSON file containing the microstructure time series.
    F_average : numpy.ndarray, shape (3, 3)
        Average deformation gradient (unitless).
    new_grid_cell : list of int, length 3
        Number of cells (Nx, Ny, Nz) of the new grid to remesh onto.
    snapshot_index : int, optional
        Target snapshot index to use for voxel centroids. Default is -1 (last).
    spacing_sigfig : int, optional
        Reserved for consistency with other workflow steps. Not used in this
        function at the moment. Default is 1.
    verbose : bool, optional
        If True, prints progress and key computed values. Default is True.

    Returns
    -------
    idx : numpy.ndarray, shape (Nx, Ny, Nz)
        For each new-grid cell, the index into the original voxel list
        (0..Nvox-1) of the nearest voxel centroid under periodic boundary
        conditions.
    box : numpy.ndarray, shape (3,)
        Periodic box lengths (Lx, Ly, Lz) used for the remeshing search.

    Notes
    -----
    - The mapping is computed using a periodic cKDTree query on centroid positions.
    - To reduce boundary artifacts, the voxel centroid cloud can be repeated
      periodically using `repeats`. In your current workflow, repeats may be [1,1,1],
      which is valid when `boxsize=box` is used.
    - This function assumes voxel centroid coordinates are in the same length unit
      as the grid stored in the JSON (typically meters), and that `F_average` is unitless.
    """

    # --------------------------
    # local helpers
    # --------------------------
    def _p(*args) -> None:
        """Send a progress message to the configured output.

        Parameters
        ----------
        *args : object
            Items to include in the progress message.

        Returns
        -------
        None
            Emits progress information when enabled.
        """
        if verbose:
            print(*args)

    def shortest_linear_combinations(bases: np.ndarray, max_coeff=3, max_candidates=200) -> np.ndarray:
        """
        Generate short lattice vectors as integer linear combinations of basis vectors.

        Parameters
        ----------
        bases : numpy.ndarray, shape (3, 3)
            Basis vectors as rows.
        max_coeff : int, optional
            Coefficient range is [-max_coeff, ..., +max_coeff]. Default is 3.
        max_candidates : int, optional
            Return only the `max_candidates` shortest vectors by norm. Default is 200.

        Returns
        -------
        vecs : numpy.ndarray, shape (m, 3)
            Candidate vectors sorted by norm (shortest first).
        """
        coeffs = range(-max_coeff, max_coeff + 1)
        coeffs_arr = np.stack([n.ravel() for n in np.meshgrid(*[coeffs] * len(bases), indexing='ij')],
                              axis=1)

        coeffs_arr = coeffs_arr[np.any(coeffs_arr != 0, axis=1)]  # remove zero tuple
        vecs = coeffs_arr @ bases  # lattice vectors

        if max_candidates is not None:
            norms = np.linalg.norm(vecs, axis=1)
            idx = np.argpartition(norms, max_candidates - 1)[:max_candidates]  # O(N), not full sort
            vecs = vecs[idx[np.argsort(norms[idx])]]  # sort those by actual norm and use as index

        return vecs

    def shortest_aligned(vectors: np.ndarray) -> dict:
        """
        From a set of 3D vectors, find the shortest vector aligned with each global basis vector.

        'Aligned with a basis' means that only that vector component is nonzero
        (within tolerance). Example: [1.42,0,0] is aligned with the x-axis,
        whereas [3.2,0,1.1] is not aligned with any axis.

        Parameters
        ----------
        vectors : array-like, shape (N, 3)
            List/array of 3D vectors.

        Returns
        -------
        result : dict
            Keys: 'x', 'y', 'z'.
                Values: shortest aligned vector (np.ndarray of shape (3,)) or None if none found.
        """
        arr = np.asarray(vectors, dtype=float)
        result = {'x': None, 'y': None, 'z': None}

        for idx, axis in enumerate(result.keys()):
            aligned = arr[np.all(np.isclose(np.delete(arr, idx, axis=1), 0.0, atol=1e-12), axis=1)]
            if aligned.size != 0: result[axis] = aligned[np.argmin(np.linalg.norm(aligned, axis=1))]

        return result

    def repeat_points(points: np.ndarray, repeats: np.ndarray, shifts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Expand a point cloud by repeating it along x, y, z.

        Parameters
        ----------
        points : array-like, shape (N,3)
            Original point cloud.
        repeats : int, len (3)
            Number of repeats along (x, y, z). Must be >= 1.
        shifts : array-like, shape (3,3)
            Shift vector per repeat along each axis.

        Returns
        -------
        expanded : numpy.ndarray, shape (N*prod(repeats),3)
            Expanded point cloud with translated copies.
        origin_indices : numpy.ndarray, shape (N*prod(repeats),)
            For each expanded point, the index of the point in the original cloud it came from.
        """
        idx = np.array(np.meshgrid(*[np.arange(r) for r in repeats], indexing='ij')).reshape(3, -1).T
        deltas = idx @ np.asarray(shifts)
        expanded_points = (np.asarray(points)[:, None, :] + deltas[None, :, :]).reshape(-1, 3)
        origin_indices = np.repeat(np.arange(len(points)), deltas.shape[0])
        return (expanded_points, origin_indices)

    def coordinates0_point(cells, size, origin=np.zeros(3)) -> np.ndarray:
        """
        Cell center positions (undeformed).

        Parameters
        ----------
        cells : sequence of int, len (3)
            Number of cells.
        size : sequence of float, len (3)
            Physical size of the periodic field.
        origin : sequence of float, len(3), optional
            Physical origin of the periodic field. Defaults to [0.0,0.0,0.0].

        Returns
        -------
        x_p_0 : numpy.ndarray, shape (:,:,:,3)
            Undeformed cell center coordinates.
        """
        size_ = np.array(size, float)
        start = origin + size_ / np.array(cells, np.int64) * .5
        end = origin + size_ - size_ / np.array(cells, np.int64) * .5

        return np.stack(np.meshgrid(np.linspace(start[0], end[0], cells[0]),
                                    np.linspace(start[1], end[1], cells[1]),
                                    np.linspace(start[2], end[2], cells[2]), indexing='ij'), axis=-1)

    # --------------------------
    # validate inputs
    # --------------------------
    F_average = np.asarray(F_average, dtype=float)
    if F_average.shape != (3, 3):
        raise ValueError(f"F_average must be shape (3,3); got {F_average.shape}")

    new_grid_cell = np.asarray(new_grid_cell, dtype=int)
    if new_grid_cell.shape != (3,) or np.any(new_grid_cell <= 0):
        raise ValueError(f"new_grid_cell must be length-3 positive ints; got {new_grid_cell}")

    # --------------------------
    # load snapshot
    # --------------------------
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    micro = data["microstructure"]
    n_snap = len(micro)
    snap_idx = snapshot_index if snapshot_index >= 0 else n_snap + snapshot_index
    t_snap = micro[snap_idx].get("time", None)
    t_unit = data.get("units", {}).get("Time", "")
    snap0 = micro[0]
    snapT = micro[snapshot_index]

    # --------------------------------------------------
    # Old grid (already in meters)
    # --------------------------------------------------
    g0 = snap0["grid"]
    old_grid_size = np.asarray(g0["grid_size"], dtype=float)
    old_grid_spacing = np.asarray(g0["grid_spacing"], dtype=float)
    old_grid_cells = np.rint(old_grid_size / old_grid_spacing).astype(int)

    # --------------------------
    # build deformed basis vectors
    # --------------------------
    # Basis vectors as rows. Each row is the deformed edge vector originating from the reference box.
    # Reference edge vectors are (Lx,0,0), (0,Ly,0), (0,0,Lz). Deformed: F * edge.
    bases = (old_grid_size * F_average).T  # rows = deformed edges, shape (3,3)
    bases = np.asarray(bases, dtype=float)
    if bases.shape != (3, 3):
        raise ValueError(f"bases must be (3,3), got {bases.shape}. Check old_grid_size and F_average.")

    # --------------------------
    # find orthogonal box vectors aligned to axes
    # --------------------------
    vecs = shortest_linear_combinations(bases)
    shortest = shortest_aligned(vecs)

    if any(v is None for v in shortest.values()):
        raise ValueError(
            "Cannot find axis-aligned periodic basis from F_average and old_grid_size.\n"
            f"F_average:\n{np.array2string(F_average, precision=4, suppress_small=True)}\n"
            f"old_grid_size: {old_grid_size.tolist()}")

    box = np.linalg.norm(np.array([shortest['x'], shortest['y'], shortest['z']]), axis=1)

    # repeats along each axis to ensure KDTree has enough periodic images
    repeats = (np.ceil(box / (old_grid_size * F_average.diagonal()))).astype(int)

    if not np.all(np.isfinite(repeats)):
        raise ValueError(f"Non-finite repeats computed: {repeats}. Check F_average.diagonal().")

    if np.any(repeats < 1):
        repeats = np.maximum(repeats, 1)

    if np.any(repeats > 20):
        raise ValueError(f"Repeats too large {repeats}. Check inputs.")

    # --------------------------
    # extract points and build periodic KDTree
    # --------------------------
    points = np.asarray([v["centroid_coordinates"] for v in snapT["voxels"]], dtype=float)
    c, ids = repeat_points(points=points, repeats=repeats, shifts=bases)

    # periodic KDTree in the box
    idx = ids[spatial.cKDTree(c % box, boxsize=box).query(coordinates0_point(new_grid_cell, box))[1]]

    # --------------------------
    # progress print
    # --------------------------
    if verbose:
        def fvec(x, sig=3):
            """Format a vector for the statistics report.

            Parameters
            ----------
            x : array_like
                Numeric vector to display.
            sig : int, optional
                Number of significant digits to retain.

            Returns
            -------
            str
                Formatted vector at the requested precision.
            """
            x = np.asarray(x, dtype=float)
            return np.array2string(
                x, separator=", ", formatter={"float_kind": lambda v: f"{v:.{sig}g}"}
            )

        _p("\n" + "=" * 72)
        _p("REGRID SUMMARY")
        _p("=" * 72)
        if t_snap is None:
            _p(f"Target snapshot: index {snap_idx} (requested {snapshot_index})")
        else:
            unit_str = f" {t_unit}" if t_unit else ""
            _p(f"Target snapshot: t = {t_snap}{unit_str} (index {snap_idx})")
        _p(f"Old grid size  : {fvec(old_grid_size)}")
        _p(f"New grid cells : {new_grid_cell.tolist()}")
        _p(f"Box (Lx,Ly,Lz) : {fvec(box)}")
        _p(f"Repeats        : {repeats.tolist()}")
        _p("F_average:")
        _p(np.array2string(F_average, precision=4, suppress_small=True))
        _p(f"Centroids      : {points.shape[0]}")
        _p(f"Expanded pts   : {c.shape[0]}")
        _p(f"Mapped cells   : {idx.size}")
        _p(f"Mapped cells shape      : {idx.shape}")
        _p(f"Mapped cells dtype      : {idx.dtype}")
        _p(f"Mapped cells min/max    : {idx.min()} / {idx.max()}")
        _p(f"Mapped cells idx        : {np.unique(idx).size} (out of {points.shape[0]})")
        missing = np.setdiff1d(np.arange(points.shape[0]), np.unique(idx))
        _p("Missing voxel ids:", missing)
        _p("=" * 72 + "\n")

    return idx, box

def append_regridded_snapshot(
    json_path: Union[str, Path],
    idx: np.ndarray,
    grid_size_new: List[float],
    grid_spacing_new: List[float],
    voxel_counts_new: List[int],
    *,
    snapshot_index: int = -1,
    out_path: Union[str, Path, None] = None,
    verbose: bool = True,
) -> Path:
    """
    Append a regridded copy of a target snapshot to the microstructure time series.

    The target snapshot (selected by `snapshot_index`) is preserved unchanged.
    A new snapshot is appended at the end of ``data["microstructure"]`` with:
      - updated grid metadata (regular grid),
      - regridded voxel geometry (index, centroid, id, volume),
      - voxel fields copied from the source snapshot via the mapping `idx`.

    Mapping convention
    ------------------
    `idx` is a 3D integer array of shape (Nx, Ny, Nz) with 0-based indexing:
        src_linear = idx[i, j, k]
    where (i, j, k) correspond to the new-grid cell indices (0-based).
    The JSON voxel list is written in **k-fastest** order (as you observed):
        voxel 1: [1,1,1], voxel 2: [1,1,2], ...

    Fields copied vs updated
    ------------------------
    Copied from the source voxel (selected by `idx[i,j,k]`):
      - grain_id
      - orientation
      - deformation_gradient
      - first_piola_kirchhoff_stress
      - strain

    Updated (recomputed) in the new voxel:
      - voxel_id            (contiguous 1..Nnew)
      - voxel_index         ([i+1, j+1, k+1], 1-based)
      - centroid_coordinates (regular grid cell centers)
      - voxel_volume        (uniform; product of `grid_spacing_new`)

    Parameters
    ----------
    json_path : str or pathlib.Path
        Path to the input JSON file.
    idx : numpy.ndarray, shape (Nx, Ny, Nz)
        Mapping from new-grid cells to indices of the source snapshot voxel list.
        Must be integer indices in [0, n_old-1].
    grid_size_new : list of float, length 3
        New physical grid size.
    grid_spacing_new : list of float, length 3
        New uniform grid spacing.
    voxel_counts_new : list of int, length 3
        New voxel counts (Nx, Ny, Nz). Must match `idx.shape`.
    snapshot_index : int, optional
        Snapshot to regrid. Default is -1 (last snapshot).
    out_path : str or pathlib.Path or None, optional
        If provided, write to this path; otherwise overwrite `json_path`.
    verbose : bool, optional
        Print a short summary. Default is True.

    Returns
    -------
    pathlib.Path
        Path to the written JSON file.

    Raises
    ------
    ValueError
        If `idx.shape` does not match `voxel_counts_new`, or if `idx` contains
        indices outside the source voxel list range.
    KeyError
        If required copied fields are missing from the source voxel dict.
    """

    def _p(*args) -> None:
        """Send a progress message to the configured output.

        Parameters
        ----------
        *args : object
            Items to include in the progress message.

        Returns
        -------
        None
            Emits progress information when enabled.
        """
        if verbose:
            print(*args)

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    micro = data["microstructure"]

    n = len(micro)
    src_idx = snapshot_index if snapshot_index >= 0 else n + snapshot_index
    src_snap = micro[src_idx]

    # ---- validate mapping shape/range
    idx = np.asarray(idx, dtype=int)
    Nx, Ny, Nz = map(int, voxel_counts_new)
    if idx.shape != (Nx, Ny, Nz):
        raise ValueError(f"idx.shape {idx.shape} != voxel_counts_new {(Nx, Ny, Nz)}")

    old_voxels = src_snap["voxels"]
    n_old = len(old_voxels)
    if idx.min() < 0 or idx.max() >= n_old:
        raise ValueError(f"idx out of range: min={idx.min()}, max={idx.max()}, n_old={n_old}")

    # ---- build the new snapshot (keep time and grains as-is)
    new_snap = copy.deepcopy(src_snap)

    # ---- geometry from new grid
    spacing = np.asarray(grid_spacing_new, dtype=float)
    size = np.asarray(grid_size_new, dtype=float)
    if spacing.shape != (3,) or size.shape != (3,):
        raise ValueError("grid_spacing_new and grid_size_new must be length-3.")

    # If you later store/need a non-zero origin, replace this with it.
    origin = np.zeros(3, dtype=float)

    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])

    # ---- build new voxel list in JSON order: k-fastest
    new_voxels: List[dict] = []
    vid = 1

    # copied keys (strict subset)
    COPY_KEYS = (
        "grain_id",
        "orientation",
        "deformation_gradient",
        "stress",
        "strain",
    )

    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            for k in range(1, Nz + 1):
                src = old_voxels[int(idx[i - 1, j - 1, k - 1])]

                # regular cell-center centroid
                cx = float(origin[0] + (i - 0.5) * spacing[0])
                cy = float(origin[1] + (j - 0.5) * spacing[1])
                cz = float(origin[2] + (k - 0.5) * spacing[2])

                # build new voxel dict with ONLY requested fields
                v_new = {
                    # UPDATED
                    "voxel_id": vid,
                    "voxel_index": [i, j, k],
                    "centroid_coordinates": [cx, cy, cz],
                    "voxel_volume": voxel_volume,
                }

                # COPIED (strict)
                for key in COPY_KEYS:
                    if key not in src:
                        raise KeyError(f"Source voxel missing required key '{key}'.")
                    v_new[key] = copy.deepcopy(src[key])

                new_voxels.append(v_new)
                vid += 1

    # ---- update grid in the copied snapshot
    new_snap["grid"]["status"] = "undeformed"
    new_snap["grid"]["grid_size"] = [float(x) for x in grid_size_new]
    new_snap["grid"]["grid_spacing"] = [float(x) for x in grid_spacing_new]

    # ---- replace voxels
    new_snap["voxels"] = new_voxels

    # ---- append as new snapshot
    micro.append(new_snap)
    new_index = len(micro) - 1

    _p(f"Source snapshot kept: index {src_idx}, time={src_snap.get('time', None)}")
    _p(f"Appended regridded snapshot: index {new_index}, time={new_snap.get('time', None)}")
    _p(f"Voxels: {n_old} -> {len(new_voxels)}; grid status='regular'")
    _p(f"Uniform voxel_volume: {voxel_volume:g}")

    out = Path(out_path) if out_path is not None else Path(json_path)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out

def build_and_save_stats_data(
    initial_state: Dict[str, Any] | None,
    regridded_state: Dict[str, Any],
    json_updated: Union[str, Path],
    *,
    filename: str = "stats_data.json",
) -> Dict[str, Any]:
    """
    Build the STATS_DATA dictionary (exact structure as provided) and save it as JSON
    next to the data_object.json file.

    Parameters
    ----------
    initial_state
        Statistics dict returned by `knpy.core.rve_stats.get_stats_vox` for the initial mesh.
        Can be None.
    regridded_state
        Statistics dict returned by `knpy.core.rve_stats.get_stats_vox` for the regridded mesh.
    json_updated
        Path to the data_object.json file (used only to locate output directory).
    filename
        Output JSON filename saved next to `json_updated`.

    Returns
    -------
    dict
        STATS_DATA with keys: "semi_axes", "aspect", "eq_diam".
    """
    # ========================= CAPTURE PLOTS FOR STEP 15 (NO DISPLAY) ===============================
    STATS_DATA = {}

    # ---- Extract arrays, using what the stats already provide ---------------------------------------
    a_i = np.asarray((initial_state or {}).get('a', []), float).ravel()
    b_i = np.asarray((initial_state or {}).get('b', []), float).ravel()
    c_i = np.asarray((initial_state or {}).get('c', []), float).ravel()
    a_s_i   =  (initial_state or {}).get('a_scale', None)
    a_sig_i =  (initial_state or {}).get('a_sig', None)
    b_s_i   =  (initial_state or {}).get('b_scale', None)
    b_sig_i =  (initial_state or {}).get('b_sig', None)
    c_s_i   =  (initial_state or {}).get('c_scale', None)
    c_sig_i =  (initial_state or {}).get('c_sig', None)

    ar_i = np.asarray((initial_state or {}).get('ar', []), float).ravel()
    ar_s_i  = (initial_state or {}).get('ar_scale', None)
    ar_sig_i= (initial_state or {}).get('ar_sig', None)
    eq_i    = np.asarray((initial_state or {}).get('eqd', []), float).ravel()
    eq_s_i  = (initial_state or {}).get('eqd_scale', None)
    eq_sig_i= (initial_state or {}).get('eqd_sig', None)

    a_r = np.asarray(regridded_state.get('a', []), float).ravel()
    b_r = np.asarray(regridded_state.get('b', []), float).ravel()
    c_r = np.asarray(regridded_state.get('c', []), float).ravel()
    a_s_r   =  (regridded_state or {}).get('a_scale', None)
    a_sig_r =  (regridded_state or {}).get('a_sig', None)
    b_s_r   =  (regridded_state or {}).get('b_scale', None)
    b_sig_r =  (regridded_state or {}).get('b_sig', None)
    c_s_r   =  (regridded_state or {}).get('c_scale', None)
    c_sig_r =  (regridded_state or {}).get('c_sig', None)

    ar_r = np.asarray(regridded_state.get('ar', []), float).ravel()
    ar_s_r  = regridded_state.get('ar_scale', None)
    ar_sig_r= regridded_state.get('ar_sig', None)
    eq_r    = np.asarray(regridded_state.get('eqd', []), float).ravel()
    eq_s_r  = (regridded_state or {}).get('eqd_scale', None)
    eq_sig_r= (regridded_state or {}).get('eqd_sig', None)

    # Semi-axes pooled y-limit (for boxplots) + pooled x-limit (value domain for alt plots)
    xmin_gl_i, xmin_gl_r = np.inf, np.inf
    xmax_gl_i, xmax_gl_r = 0., 0.
    for key in ['a', 'b', 'c']:
        xmin_gl_i = min(xmin_gl_i, min(initial_state[key]))
        xmax_gl_i = max(xmax_gl_i, max(initial_state[key]))
        xmin_gl_r = min(xmin_gl_r, min(regridded_state[key]))
        xmax_gl_r = max(xmax_gl_r, max(regridded_state[key]))

    # Aspect ratio and x-limit
    xmin_ar_i, xmin_ar_r = np.inf, np.inf
    xmax_ar_i, xmax_ar_r = 0., 0.
    xmin_ar_i = min(xmin_ar_i, min(initial_state['ar']))
    xmax_ar_i = max(xmax_ar_i, max(initial_state['ar']))
    xmin_ar_r = min(xmin_ar_r, min(regridded_state['ar']))
    xmax_ar_r = max(xmax_ar_r, max(regridded_state['ar']))

    # Equivalent diameter pooled x- and y-limits (value domain; no bins)
    xmin_eq_i, xmin_eq_r = np.inf, np.inf
    xmax_eq_i, xmax_eq_r = 0., 0.
    xmin_eq_i = min(xmin_eq_i, min(initial_state['eqd']))
    xmax_eq_i = max(xmax_eq_i, max(initial_state['eqd']))
    xmin_eq_r = min(xmin_eq_r, min(regridded_state['eqd']))
    xmax_eq_r = max(xmax_eq_r, max(regridded_state['eqd']))

    STATS_DATA = {
        'semi_axes': {
            'initial':   {'a': a_i, 'b': b_i, 'c': c_i, 'a_scale': a_s_i, 'a_sig': a_sig_i, 'b_scale': b_s_i, 'b_sig': b_sig_i, 'c_scale': c_s_i, 'c_sig': c_sig_i, 'xmin_gl': xmin_gl_i, 'xmax_gl': xmax_gl_i},
            'regridded': {'a': a_r, 'b': b_r, 'c': c_r, 'a_scale': a_s_r, 'a_sig': a_sig_r, 'b_scale': b_s_r, 'b_sig': b_sig_r, 'c_scale': c_s_r, 'c_sig': c_sig_r, 'xmin_gl': xmin_gl_r, 'xmax_gl': xmax_gl_r},
        },
        'aspect': {
            'initial':   {'ar': ar_i, 'ar_scale': ar_s_i, 'ar_sig': ar_sig_i, 'xmin_ar_i': xmin_ar_i, 'xmax_ar_i': xmax_ar_i},
            'regridded': {'ar': ar_r, 'ar_scale': ar_s_r, 'ar_sig': ar_sig_r, 'xmin_ar_r': xmin_ar_r, 'xmax_ar_r': xmax_ar_r},
        },
        'eq_diam': {
            'initial':   {'eqd': eq_i, 'eqd_scale': eq_s_i, 'eqd_sig': eq_sig_i, 'xmin_eq_i': xmin_eq_i, 'xmax_eq_i': xmax_eq_i},
            'regridded': {'eqd': eq_r, 'eqd_scale': eq_s_r, 'eqd_sig': eq_sig_r, 'xmin_eq_r': xmin_eq_r, 'xmax_eq_r': xmax_eq_r},
        },
    }

    # --- Save STATS_DATA next to json_updated ---
    def _json_default(o):
        """Encode numerical values for a JSON writer.

        Parameters
        ----------
        o : object
            Value to inspect or convert.

        Returns
        -------
        object
            JSON-compatible list, scalar or textual fallback.
        """
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return str(o)

    out_dir = Path(json_updated).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(STATS_DATA, default=_json_default, indent=2))

    return STATS_DATA



@dataclass
class VoxelMesh:
    """
    Minimal mesh object compatible with knpy.core.rve_stats.get_stats_vox(mesh,...).

    Expected public attributes:
      - nodes            : (Nnodes, 3) float array
      - voxel_dict       : {voxel_id: [n1..n8]}  (1-based node ids)
      - grain_dict       : {grain_id: [voxel_id, ...]}
      - grain_phase_dict : {grain_id: phase_id}
    """
    nodes: np.ndarray
    voxel_dict: Dict[int, List[int]]
    grain_dict: Dict[int, List[int]]
    grain_phase_dict: Dict[int, int]

    @staticmethod
    def _grid_from_snapshot(snap: Mapping[str, Any]) -> Tuple[np.ndarray, int, int, int]:
        """
        Read grid info from the snapshot.

        Expects:
          snap["grid"]["status"]        : "undeformed" (required)
          snap["grid"]["grid_size"]     : [Lx, Ly, Lz]
          snap["grid"]["grid_spacing"]  : [dx, dy, dz]

        Parameters
        ----------
        snap : dict
            Microstructure snapshot containing grid and state data.

        Returns
        -------
        tuple
            Voxel spacing and grid counts along x, y and z.
        """
        grid = snap.get("grid", None)
        if not isinstance(grid, Mapping):
            raise KeyError("Snapshot is missing required key: snap['grid'].")

        status = str(grid.get("status", "")).strip().lower()
        if status != "undeformed":
            raise RuntimeError(
                f"Mesh creation requires an undeformed regular grid, but got grid.status='{grid.get('status')}'."
            )

        size = np.asarray(grid.get("grid_size", None), dtype=float)
        spacing = np.asarray(grid.get("grid_spacing", None), dtype=float)

        if size.shape != (3,):
            raise ValueError(f"Expected snap['grid']['grid_size'] to be length-3, got {grid.get('grid_size')}.")
        if spacing.shape != (3,):
            raise ValueError(f"Expected snap['grid']['grid_spacing'] to be length-3, got {grid.get('grid_spacing')}.")

        # Require regular isotropic spacing (your node generation assumes single dx)
        if not np.allclose(spacing, spacing[0], rtol=0, atol=1e-12):
            raise ValueError(
                f"Expected isotropic grid spacing (dx=dy=dz) for this mesh builder, got {spacing.tolist()}."
            )

        # --- Robust voxel counts (round instead of truncating) ---
        ratio = size / spacing  # e.g. [15, 42, 24.9999999999998]
        n = np.rint(ratio).astype(int)  # -> [15, 42, 25]

        # Validate that the ratio was indeed near-integer (protects against bad metadata)
        if not np.allclose(ratio, n, rtol=0, atol=1e-10):
            raise ValueError(
                    "grid_size/grid_spacing is not near-integer. "
                    f"ratio={ratio.tolist()}, rounded={n.tolist()}, "
                    f"grid_size={size.tolist()}, grid_spacing={spacing.tolist()}"
            )

        Nx, Ny, Nz = map(int, n.tolist())
        return spacing, Nx, Ny, Nz

    @staticmethod
    def _length_unit_to_scale_to_um(length_unit: Any) -> float:
        """
        Return scale factor to convert coordinates to micrometers (µm).

        Parameters
        ----------
        length_unit : str
            Unit symbol in the snapshot metadata.

        Returns
        -------
        float
            Multiplier converting stored lengths to micrometres.
        """
        if length_unit is None:
            raise KeyError("Missing data['units']['Length'] in JSON; cannot decide unit conversion.")

        s = str(length_unit).strip().lower()
        s = s.replace("µ", "u")  # normalize µm -> um
        s = re.sub(r"\s+", "", s)

        # meters
        if s in {"m", "meter", "meters", "metre", "metres"}:
            return 1e6

        # micrometers
        if s in {"um", "micrometer", "micrometers", "micrometre", "micrometres"}:
            return 1.0

        raise ValueError(f"Unsupported length unit in data['units']['Length']: {length_unit!r}")

    @classmethod
    def from_dataObject(
            cls,
            json_path: Union[str, Path],
            *,
            snapshot_index: int = -1,
            origin_mode: str = "centroid_min",  # "centroid_min" or "json_origin"
            convert_to_um: bool = True,
    ) -> "VoxelMesh":

        """Read mesh and grain membership from a stored data object.

        Parameters
        ----------
        json_path : str or pathlib.Path
            Path to the microstructure JSON file.
        snapshot_index : int, optional
            Snapshot position in the file.
        origin_mode : str, optional
            Convention for locating the grid origin.
        convert_to_um : bool, optional
            Convert physical coordinates to micrometres.

        Returns
        -------
        object
            Mesh reconstructed from the chosen snapshot.
        """
        json_path = Path(json_path)
        data = json.loads(json_path.read_text())

        # Decide scaling from JSON units
        scale_to_um = 1.0
        if convert_to_um:
            units = data.get("units", {})
            if not isinstance(units, Mapping):
                raise KeyError("Missing or invalid 'units' object in JSON.")
            scale_to_um = cls._length_unit_to_scale_to_um(units.get("Length", None))

        snaps = data.get("microstructure", [])
        if not isinstance(snaps, list) or len(snaps) == 0:
            raise ValueError("No snapshots found in JSON under key 'microstructure'.")

        snap = snaps[snapshot_index]
        vox = snap.get("voxels", None)
        if not isinstance(vox, list) or len(vox) == 0:
            raise ValueError("Snapshot has no 'voxels' list or it is empty.")

        # --- grid from snapshot (status check + Nx,Ny,Nz + dx) ---
        spacing, Nx, Ny, Nz = cls._grid_from_snapshot(snap)
        dx = float(spacing[0])

        # --- grain table ---
        gr_table = {int(g["grain_id"]): g for g in snap.get("grains", []) if "grain_id" in g}

        # --- origin selection ---
        grid = snap.get("grid", {})
        origin_json = grid.get("origin", None)
        if isinstance(origin_json, (list, tuple)) and len(origin_json) == 3:
            origin_json = np.asarray(origin_json, dtype=float)
        else:
            origin_json = None

        C = np.asarray([v["centroid_coordinates"] for v in vox], dtype=float)
        origin_centroid = C.min(axis=0) - 0.5 * dx

        origin = origin_centroid
        if origin_mode == "json_origin" and origin_json is not None:
            origin = origin_json

        # --- nodes ---
        ii, jj, kk = np.meshgrid(
            np.arange(Nx + 1), np.arange(Ny + 1), np.arange(Nz + 1), indexing="ij"
        )
        nodes = np.column_stack((
            origin[0] + ii.ravel() * dx,
            origin[1] + jj.ravel() * dx,
            origin[2] + kk.ravel() * dx,
        )).astype(float)

        if convert_to_um and scale_to_um != 1.0:
            nodes *= scale_to_um

        # --- connectivity + grain maps ---
        voxel_dict: Dict[int, List[int]] = {}
        grain_dict: Dict[int, List[int]] = {}
        grain_phase_dict: Dict[int, int] = {}

        stride_j = (Nz + 1)
        stride_i = (Ny + 1) * (Nz + 1)

        for v in vox:
            vid = int(v["voxel_id"])
            i, j, k = (int(v["voxel_index"][0]) - 1,
                       int(v["voxel_index"][1]) - 1,
                       int(v["voxel_index"][2]) - 1)

            # Recommended guard
            if not (0 <= i < Nx and 0 <= j < Ny and 0 <= k < Nz):
                raise ValueError(
                    f"voxel_index out of bounds for grid (Nx,Ny,Nz)=({Nx},{Ny},{Nz}): "
                    f"voxel_id={vid}, voxel_index={v['voxel_index']}"
                )

            n000 = 1 + i * stride_i + j * stride_j + k
            n100 = 1 + (i + 1) * stride_i + j * stride_j + k
            n010 = 1 + i * stride_i + (j + 1) * stride_j + k
            n110 = 1 + (i + 1) * stride_i + (j + 1) * stride_j + k
            n001 = 1 + i * stride_i + j * stride_j + (k + 1)
            n101 = 1 + (i + 1) * stride_i + j * stride_j + (k + 1)
            n011 = 1 + i * stride_i + (j + 1) * stride_j + (k + 1)
            n111 = 1 + (i + 1) * stride_i + (j + 1) * stride_j + (k + 1)

            # keep your corner order exactly
            voxel_dict[vid] = [n101, n100, n000, n001, n111, n110, n010, n011]

            gid = int(v["grain_id"])
            grain_dict.setdefault(gid, []).append(vid)

        for gid in grain_dict.keys():
            grain_phase_dict[gid] = int(gr_table.get(gid, {}).get("phase_id", 0))

        return cls(
            nodes=nodes,
            voxel_dict=voxel_dict,
            grain_dict=grain_dict,
            grain_phase_dict=grain_phase_dict,
        )

def build_stats_data(
    initial_state: Dict[str, Any] | None,
    regridded_state: Dict[str, Any],
    json_updated: Union[str, Path],
    *,
    filename: str = "stats_data.json",
) -> Dict[str, Any]:
    """
    Build the STATS_DATA dictionary (exact structure as provided) and save it as JSON
    next to the data_object.json file.

    Parameters
    ----------
    initial_state
        Statistics dict returned by `knpy.core.rve_stats.get_stats_vox` for the initial mesh.
        Can be None.
    regridded_state
        Statistics dict returned by `knpy.core.rve_stats.get_stats_vox` for the regridded mesh.
    json_updated
        Path to the data_object.json file (used only to locate output directory).
    filename
        Output JSON filename saved next to `json_updated`.

    Returns
    -------
    dict
        STATS_DATA with keys: "semi_axes", "aspect", "eq_diam".
    """
    # ========================= CAPTURE PLOTS FOR STEP 15 (NO DISPLAY) ===============================
    global STATS_DATA
    STATS_DATA = {}

    # ---- Extract arrays, using what the stats already provide ---------------------------------------
    a_i = np.asarray((initial_state or {}).get('a', []), float).ravel()
    b_i = np.asarray((initial_state or {}).get('b', []), float).ravel()
    c_i = np.asarray((initial_state or {}).get('c', []), float).ravel()
    a_s_i   =  (initial_state or {}).get('a_scale', None)
    a_sig_i =  (initial_state or {}).get('a_sig', None)
    b_s_i   =  (initial_state or {}).get('b_scale', None)
    b_sig_i =  (initial_state or {}).get('b_sig', None)
    c_s_i   =  (initial_state or {}).get('c_scale', None)
    c_sig_i =  (initial_state or {}).get('c_sig', None)

    ar_i = np.asarray((initial_state or {}).get('ar', []), float).ravel()
    ar_s_i  = (initial_state or {}).get('ar_scale', None)
    ar_sig_i= (initial_state or {}).get('ar_sig', None)
    eq_i    = np.asarray((initial_state or {}).get('eqd', []), float).ravel()
    eq_s_i  = (initial_state or {}).get('eqd_scale', None)
    eq_sig_i= (initial_state or {}).get('eqd_sig', None)

    a_r = np.asarray(regridded_state.get('a', []), float).ravel()
    b_r = np.asarray(regridded_state.get('b', []), float).ravel()
    c_r = np.asarray(regridded_state.get('c', []), float).ravel()
    a_s_r   =  (regridded_state or {}).get('a_scale', None)
    a_sig_r =  (regridded_state or {}).get('a_sig', None)
    b_s_r   =  (regridded_state or {}).get('b_scale', None)
    b_sig_r =  (regridded_state or {}).get('b_sig', None)
    c_s_r   =  (regridded_state or {}).get('c_scale', None)
    c_sig_r =  (regridded_state or {}).get('c_sig', None)

    ar_r = np.asarray(regridded_state.get('ar', []), float).ravel()
    ar_s_r  = regridded_state.get('ar_scale', None)
    ar_sig_r= regridded_state.get('ar_sig', None)
    eq_r    = np.asarray(regridded_state.get('eqd', []), float).ravel()
    eq_s_r  = (regridded_state or {}).get('eqd_scale', None)
    eq_sig_r= (regridded_state or {}).get('eqd_sig', None)

    # Semi-axes pooled y-limit (for boxplots) + pooled x-limit (value domain for alt plots)
    xmin_gl_i, xmin_gl_r = np.inf, np.inf
    xmax_gl_i, xmax_gl_r = 0., 0.
    for key in ['a', 'b', 'c']:
        xmin_gl_i = min(xmin_gl_i, min(initial_state[key]))
        xmax_gl_i = max(xmax_gl_i, max(initial_state[key]))
        xmin_gl_r = min(xmin_gl_r, min(regridded_state[key]))
        xmax_gl_r = max(xmax_gl_r, max(regridded_state[key]))

    # Aspect ratio and x-limit
    xmin_ar_i, xmin_ar_r = np.inf, np.inf
    xmax_ar_i, xmax_ar_r = 0., 0.
    xmin_ar_i = min(xmin_ar_i, min(initial_state['ar']))
    xmax_ar_i = max(xmax_ar_i, max(initial_state['ar']))
    xmin_ar_r = min(xmin_ar_r, min(regridded_state['ar']))
    xmax_ar_r = max(xmax_ar_r, max(regridded_state['ar']))

    # Equivalent diameter pooled x- and y-limits (value domain; no bins)
    xmin_eq_i, xmin_eq_r = np.inf, np.inf
    xmax_eq_i, xmax_eq_r = 0., 0.
    xmin_eq_i = min(xmin_eq_i, min(initial_state['eqd']))
    xmax_eq_i = max(xmax_eq_i, max(initial_state['eqd']))
    xmin_eq_r = min(xmin_eq_r, min(regridded_state['eqd']))
    xmax_eq_r = max(xmax_eq_r, max(regridded_state['eqd']))

    STATS_DATA = {
        'semi_axes': {
            'initial':   {'a': a_i, 'b': b_i, 'c': c_i, 'a_scale': a_s_i, 'a_sig': a_sig_i, 'b_scale': b_s_i, 'b_sig': b_sig_i, 'c_scale': c_s_i, 'c_sig': c_sig_i, 'xmin_gl': xmin_gl_i, 'xmax_gl': xmax_gl_i},
            'regridded': {'a': a_r, 'b': b_r, 'c': c_r, 'a_scale': a_s_r, 'a_sig': a_sig_r, 'b_scale': b_s_r, 'b_sig': b_sig_r, 'c_scale': c_s_r, 'c_sig': c_sig_r, 'xmin_gl': xmin_gl_r, 'xmax_gl': xmax_gl_r},
        },
        'aspect': {
            'initial':   {'ar': ar_i, 'ar_scale': ar_s_i, 'ar_sig': ar_sig_i, 'xmin_ar_i': xmin_ar_i, 'xmax_ar_i': xmax_ar_i},
            'regridded': {'ar': ar_r, 'ar_scale': ar_s_r, 'ar_sig': ar_sig_r, 'xmin_ar_r': xmin_ar_r, 'xmax_ar_r': xmax_ar_r},
        },
        'eq_diam': {
            'initial':   {'eqd': eq_i, 'eqd_scale': eq_s_i, 'eqd_sig': eq_sig_i, 'xmin_eq_i': xmin_eq_i, 'xmax_eq_i': xmax_eq_i},
            'regridded': {'eqd': eq_r, 'eqd_scale': eq_s_r, 'eqd_sig': eq_sig_r, 'xmin_eq_r': xmin_eq_r, 'xmax_eq_r': xmax_eq_r},
        },
    }

    # --- Save STATS_DATA next to json_updated ---
    def _json_default(o):
        """Encode numerical values for a JSON writer.

        Parameters
        ----------
        o : object
            Value to inspect or convert.

        Returns
        -------
        object
            JSON-compatible list, scalar or textual fallback.
        """
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return str(o)

    out_dir = Path(json_updated).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(STATS_DATA, default=_json_default, indent=2))

    return STATS_DATA

