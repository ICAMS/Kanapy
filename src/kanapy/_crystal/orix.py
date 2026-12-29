"""orix adapter for sample-to-crystal Bunge rotations."""
from functools import lru_cache

import numpy as np
from orix.crystal_map import Phase
from orix.quaternion import Orientation, Rotation

from . import left_multiply


@lru_cache(maxsize=64)
def _group(name):
    """Resolve a crystallographic point group by name.

    Parameters
    ----------
    name : str
        Crystallographic point group name.

    Returns
    -------
    Symmetry
        Point group resolved by orix.
    """
    if not isinstance(name, str) or not name:
        raise ValueError('Expected a crystallographic point group name')
    group = Phase(point_group=name).point_group
    if group is None:
        raise ValueError(f'Unknown point group {name!r}')
    return group


def _rotation(q):
    """Construct an orix rotation batch.

    Parameters
    ----------
    q : array_like
        Scalar-first unit quaternions with final dimension four.

    Returns
    -------
    Rotation
        Validated rotations flattened into one batch.
    """
    q = np.asarray(q, dtype=float)
    if q.shape[-1:] != (4,) or not np.allclose(np.linalg.norm(q, axis=-1), 1., atol=1e-7, rtol=0):
        raise ValueError('Expected unit quaternions')
    return Rotation(q.reshape(-1, 4))


def _degrees(unit):
    """Validate the angular unit for orix conversion.

    Parameters
    ----------
    unit : str
        Angular unit, rad or deg.

    Returns
    -------
    bool
        True for degrees and False for radians.
    """
    if unit not in ('rad', 'deg'):
        raise ValueError('Expected rad or deg')
    return unit == 'deg'


class OrixBackend:
    def from_euler(self, euler, unit='rad'):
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
        angles = np.asarray(euler, dtype=float)
        if angles.shape[-1:] != (3,) or not np.isfinite(angles).all():
            raise ValueError('Expected finite Euler triples')
        rot = Rotation.from_euler(angles.reshape(-1, 3), direction='lab2crystal',
                                  degrees=_degrees(unit))
        return rot.data.reshape(angles.shape[:-1]+(4,))

    def to_euler(self, q, unit='rad'):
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
        return _rotation(q).to_euler(degrees=_degrees(unit)).reshape(np.shape(q)[:-1]+(3,))

    def operators(self, symmetry):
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
        return _group(symmetry).proper_subgroup.data.copy()

    def misorientation(self, q1, q2, symmetry):
        """Smallest same-phase disorientation angle in radians.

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
        q1, q2 = np.broadcast_arrays(q1, q2)
        group = _group(symmetry).proper_subgroup
        a = Orientation(_rotation(q1), symmetry=group)
        b = Orientation(_rotation(q2), symmetry=group)
        return a.angle_with(b).reshape(q1.shape[:-1])

    def mean(self, q, symmetry):
        """Markley mean of orientations aligned to the first crystal equivalent.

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
        rotations = _rotation(q).data
        if not len(rotations):
            raise ValueError('No rotations to average')
        ref = rotations[0]
        aligned = rotations.copy()
        best = abs(aligned @ ref)
        for operator in self.operators(symmetry):
            candidate = left_multiply(rotations, operator)
            score = abs(candidate @ ref)
            update = score > best
            aligned[update] = candidate[update]
            best[update] = score[update]
        _, axes = np.linalg.eigh(aligned.T @ aligned)
        result = axes[:, -1]
        return -result if result[0] < 0 else result

    def ipf_colors(self, q, symmetry, direction):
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
        from orix.plot import IPFColorKeyTSL
        from orix.vector import Vector3d
        vector = np.asarray(direction, float)
        if vector.shape != (3,) or not np.isfinite(vector).all() or not vector.any():
            raise ValueError('Expected a finite nonzero specimen direction')
        group = _group(symmetry)
        key = IPFColorKeyTSL(group, direction=Vector3d(vector).unit)
        return key.orientation2color(Orientation(_rotation(q), symmetry=group))
