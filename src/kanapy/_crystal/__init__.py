"""Crystallographic services independent of map segmentation and texture fitting."""
from typing import Protocol

import numpy as np


def left_multiply(q, operator):
    """Apply a proper crystal symmetry to a batch of sample-to-crystal rotations."""
    s, v = operator[0], operator[1:]
    return np.column_stack((s*q[:, 0] - q[:, 1:] @ v,
                            s*q[:, 1:] + q[:, :1]*v + np.cross(v, q[:, 1:])))


class CrystalBackend(Protocol):
    """Scalar-first unit quaternions, sample-to-crystal rotations, Bunge angles."""
    def from_euler(self, euler, unit='rad') -> np.ndarray: ...
    def to_euler(self, q, unit='rad') -> np.ndarray: ...
    def misorientation(self, q1, q2, symmetry) -> np.ndarray: ...
    def mean(self, q, symmetry) -> np.ndarray: ...
    def operators(self, symmetry) -> np.ndarray: ...
    def ipf_colors(self, q, symmetry, direction) -> np.ndarray: ...


def get_backend(backend='orix') -> CrystalBackend:
    """Resolve the backend per call. A service object can also be injected."""
    if not isinstance(backend, str):
        return backend
    if backend != 'orix':
        raise ValueError(f'Unsupported crystal backend {backend!r}')
    from .orix import OrixBackend
    return OrixBackend()
