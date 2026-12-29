"""Crystallographic services independent of map segmentation and texture fitting."""
from typing import Protocol

import numpy as np


def left_multiply(q, operator):
    """Apply a proper crystal symmetry to a batch of sample-to-crystal rotations.

    Parameters
    ----------
    q : array_like
        Scalar-first unit quaternions with final dimension four.
    operator : array_like
        Scalar-first quaternion for one symmetry operation.

    Returns
    -------
    ndarray
        Products with the operator on the left, one row per rotation.
    """
    s, v = operator[0], operator[1:]
    return np.column_stack((s*q[:, 0] - q[:, 1:] @ v,
                            s*q[:, 1:] + q[:, :1]*v + np.cross(v, q[:, 1:])))


class CrystalBackend(Protocol):
    """Scalar-first unit quaternions, sample-to-crystal rotations, Bunge angles."""
    def from_euler(self, euler, unit='rad') -> np.ndarray:
        """Convert Bunge angles to sample-to-crystal rotations.

        Parameters
        ----------
        euler : array_like
            Bunge Euler angles with final dimension three.
        unit : str, optional
            Angular unit, rad or deg.

        Returns
        -------
        ndarray
            Scalar-first unit quaternions with final dimension four.
        """
        ...
    def to_euler(self, q, unit='rad') -> np.ndarray:
        """Convert sample-to-crystal quaternions to Euler angles.

        Parameters
        ----------
        q : array_like
            Scalar-first unit quaternions with final dimension four.
        unit : str, optional
            Angular unit, rad or deg.

        Returns
        -------
        ndarray
            Bunge Euler triplets in the requested unit.
        """
        ...
    def misorientation(self, q1, q2, symmetry) -> np.ndarray:
        """Compute symmetry-reduced misorientations for paired rotations.

        Parameters
        ----------
        q1 : array_like
            First set of scalar-first unit quaternions.
        q2 : array_like
            Second set of paired unit quaternions.
        symmetry : str
            Crystallographic point group name.

        Returns
        -------
        ndarray
            Minimum misorientation angles in radians.
        """
        ...
    def mean(self, q, symmetry) -> np.ndarray:
        """Average orientations under crystal symmetry.

        Parameters
        ----------
        q : array_like
            Scalar-first unit quaternions with final dimension four.
        symmetry : str
            Crystallographic point group name.

        Returns
        -------
        ndarray
            Scalar-first quaternion representing the symmetry-aware mean.
        """
        ...
    def operators(self, symmetry) -> np.ndarray:
        """List the proper rotations of a crystal point group.

        Parameters
        ----------
        symmetry : str
            Crystallographic point group name.

        Returns
        -------
        ndarray
            Scalar-first quaternions of the proper symmetry subgroup.
        """
        ...
    def ipf_colors(self, q, symmetry, direction) -> np.ndarray:
        """Assign inverse pole figure colours to orientations.

        Parameters
        ----------
        q : array_like
            Scalar-first unit quaternions with final dimension four.
        symmetry : str
            Crystallographic point group name.
        direction : array_like
            Nonzero specimen direction for inverse pole figure colouring.

        Returns
        -------
        ndarray
            RGB triplets for the specified specimen direction.
        """
        ...


def get_backend(backend='orix') -> CrystalBackend:
    """Resolve the backend per call. A service object can also be injected.

    Parameters
    ----------
    backend : str or CrystalBackend, optional
        Crystallographic service instance or the orix backend name.

    Returns
    -------
    CrystalBackend
        Service implementing the requested crystallographic operations.
    """
    if not isinstance(backend, str):
        return backend
    if backend != 'orix':
        raise ValueError(f'Unsupported crystal backend {backend!r}')
    from .orix import OrixBackend
    return OrixBackend()
