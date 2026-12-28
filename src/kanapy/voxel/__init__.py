"""Native xyz-labelled voxel grids and access to Kanapy's packing workflow."""
from dataclasses import asdict, dataclass
import random

import numpy as np

from .._contracts import Contacts, GrainTable


@dataclass(frozen=True)
class Options:
    """Number of voxels along x, y and z and packing relaxation budget."""
    shape: tuple = (60, 60, 60)
    relaxation_steps: int = 500

    def __post_init__(self):
        shape = np.asarray(self.shape)
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or (shape < 1).any():
            raise ValueError('shape must contain three positive integers')
        if not isinstance(self.relaxation_steps, int) or self.relaxation_steps < 0:
            raise ValueError('Expected a nonnegative integer relaxation budget')


def _lift(labels):
    """Connect same-grain components across opposite sides by integer translations."""
    from skimage.measure import label

    components = label(labels, connectivity=1, background=-1)
    graph = {}
    for axis, step in enumerate(np.eye(3, dtype=int)):
        hi, lo = (np.take(components, i, axis) for i in (-1, 0))
        same = np.take(labels, -1, axis) == np.take(labels, 0, axis)
        for a, b in np.unique(np.column_stack((hi[same], lo[same])), axis=0):
            graph.setdefault(a, []).append((b, step))
            graph.setdefault(b, []).append((a, -step))
    shifts = np.zeros((int(components.max())+1, 3), int)
    visited = set()
    winding = set()
    for start in graph:
        if start in visited:
            continue
        visited.add(start)
        stack = [start]
        while stack:
            a = stack.pop()
            for b, step in graph[a]:
                candidate = shifts[a]+step
                if b not in visited:
                    shifts[b] = candidate
                    visited.add(b)
                    stack.append(b)
                elif np.any(shifts[b] != candidate):
                    winding.add(b)
    return shifts[components], np.unique(labels[np.isin(components, list(winding))])


class VoxelRVE:
    """An orthogonal xyz grid with phase and orientation joins by grain ID.

    Winding grains have no compact lift. Their moments use the finite window
    and their IDs are reported by winding_ids.
    """
    def __init__(self, labels, domain, phases, orientations=None):
        data = np.asarray(labels)
        if data.ndim != 3 or not data.size or data.dtype.kind not in 'iu' or (data <= 0).any():
            raise ValueError('labels must be positive grain IDs on a nonempty xyz grid')
        if int(data.max()) > np.iinfo(np.int64).max:
            raise ValueError('Grain ID exceeds int64 range')
        self.labels = data.astype(np.int64, copy=True)
        self.labels.setflags(write=False)
        self.domain = domain
        self.grain_ids = np.unique(data)
        self.phases = dict(phases)
        if set(self.phases) != set(self.grain_ids) or any(
                not isinstance(v, (int, np.integer)) or v < 0 for v in self.phases.values()):
            raise ValueError('Supply one nonnegative phase ID for every grain')
        self.orientations = orientations
        self.time = None
        self.metadata = {}
        self.microstructure = None
        self.result = None
        self.points = self.tets = self.master = self.shifts = None
        self.spacing = domain.size / np.asarray(data.shape)
        self._images = None
        self.winding_ids = np.empty(0, int)
        if domain.periodic:
            self._images, self.winding_ids = _lift(self.labels)
            self._images[np.isin(data, self.winding_ids)] = 0

    def grain_table(self):
        """Integrate cuboid moments in physical coordinates including h²/12."""
        ids, idx, count = np.unique(self.labels.ravel(), return_inverse=True, return_counts=True)
        indices = np.indices(self.labels.shape).reshape(3, -1).T
        if self._images is not None:
            indices += self._images.reshape(-1, 3)*self.labels.shape
        xyz = (indices + .5)*self.spacing
        centers = np.zeros((len(ids), 3))
        np.add.at(centers, idx, xyz)
        centers /= count[:, None]
        delta = xyz-centers[idx]
        cov = np.zeros((len(ids), 3, 3))
        np.add.at(cov, idx, delta[:, :, None]*delta[:, None, :])
        cov = cov/count[:, None, None] + np.diag(self.spacing**2/12)
        return GrainTable(ids, np.array([self.phases[g] for g in ids]),
                          count*np.prod(self.spacing), centers+self.domain.origin,
                          cov, unit=self.domain.unit)

    def contacts(self):
        """Face-contact area per grain pair and relative image translation."""
        grid = self.labels
        keys, areas = [], []
        for axis in range(3):
            other = np.roll(grid, -1, axis)
            keep = grid != other
            if self._images is None:
                np.moveaxis(keep, axis, 0)[-1] = False
                shifts = np.zeros((keep.sum(), 3), int)
            else:
                delta = self._images - np.roll(self._images, -1, axis)
                np.moveaxis(delta, axis, 0)[-1, ..., axis] += 1
                shifts = delta[keep]
            a, b = grid[keep], other[keep]
            shifts[a > b] *= -1
            keys.append(np.column_stack((np.minimum(a, b), np.maximum(a, b), shifts)))
            areas.append(np.full(len(a), np.prod(self.spacing)/self.spacing[axis]))
        contacts, inverse = np.unique(np.vstack(keys), axis=0, return_inverse=True)
        return Contacts(contacts[:, :2], np.bincount(inverse.ravel(), weights=np.concatenate(areas)),
                        contacts[:, 2:])

    def sample_labels(self, points):
        """Sample half-open cells, including the outermost upper wall for finite grids."""
        xyz = np.asarray(points, dtype=float)
        if xyz.shape[-1:] != (3,) or not np.isfinite(xyz).all():
            raise ValueError('Expected finite xyz coordinates')
        delta = xyz-self.domain.origin
        if self.domain.periodic:
            delta %= self.domain.size
        elif (delta < 0).any() or (delta > self.domain.size).any():
            raise ValueError('Point outside voxel domain')
        index = np.minimum(np.floor(delta/self.spacing).astype(int), np.array(self.labels.shape)-1)
        return self.labels[tuple(np.moveaxis(index, -1, 0))]

    def surface_faces(self, visible_ids):
        """Return outward faces of the selected voxel union, including box skin."""
        grid = self.labels
        visible = np.isin(grid, visible_ids)
        polygons, owners = [], []
        for axis in range(3):
            for side in (-1, 1):
                adjacent = np.roll(visible, -side, axis)
                np.moveaxis(adjacent, axis, 0)[-1 if side > 0 else 0] = False
                mask = visible & ~adjacent
                corners = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])
                corners[:, 0] = int(side > 0)
                offset = np.roll(corners[::side], axis, axis=1)
                xyz = np.argwhere(mask)[:, None, :] + offset
                polygons.extend(self.domain.origin + xyz*self.spacing)
                owners.extend(grid[mask])
        return polygons, np.asarray(owners, dtype=int)


def generate(target, *, domain, options=None, seed=0):
    """Pack and voxelize one phase using the existing micrometre-based engine."""
    from ..core.api import Microstructure
    from ..core.initializations import set_stats

    options = Options() if options is None else options
    if not isinstance(options, Options):
        raise TypeError('Expected voxel.Options')
    if domain.unit != 'um' or target['provenance']['length_unit'] != 'um':
        raise ValueError('Voxel generation requires a micrometre domain')
    for key in ('diameter_bounds', 'aspect_bounds'):
        if not np.isfinite(np.asarray(target[key], dtype=float)).all():
            raise ValueError(f'Voxel packing requires finite {key}')
    desc = set_stats(target['gs_param'], target['ar_param'], target['om_param'],
                     *target['diameter_bounds'], *target['aspect_bounds'], 0., np.pi,
                     periodicity=domain.periodic, VF=1., phasename='phase', phasenum=0)
    for axis, size, number in zip('xyz', domain.size, options.shape):
        desc['RVE']['side'+axis.upper()] = float(size)
        desc['RVE']['N'+axis] = int(number)
    state, py_state = np.random.get_state(), random.getstate()
    try:
        np.random.seed(seed)
        random.seed(seed)
        ms = Microstructure(descriptor=desc)
        ms.init_RVE()
        ms.pack(relaxation_steps=options.relaxation_steps)
        ms.voxelize()
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
    phases = {g: ms.mesh.grain_phase_dict[g] for g in np.unique(ms.mesh.grains)}
    result = VoxelRVE(ms.mesh.grains, domain, phases)
    result.microstructure = ms
    result.time = 0.
    result.metadata = dict(target=target, options=asdict(options), seed=seed)
    return result
