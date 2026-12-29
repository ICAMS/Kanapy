"""Native conforming tetrahedra and portable whole-grain states."""
import json
from pathlib import Path

import numpy as np

from .._contracts import Contacts, Domain, GrainTable, OrientationAssignment
from .sampling import sample_labels


def _json_value(value):
    """Convert NumPy arrays for the model archive.

    Parameters
    ----------
    value : object
        Value to inspect or convert.

    Returns
    -------
    list
        Array represented as nested native values.
    """
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f'Unsupported metadata type {type(value).__name__}')


def _index(values, name):
    """Validate mesh connectivity or identifier indices.

    Parameters
    ----------
    values : array_like
        Candidate index array.
    name : str
        Parameter name to identify in validation errors.

    Returns
    -------
    ndarray
        Validated integer indices copied into signed 64-bit storage.
    """
    a = np.asarray(values)
    if a.dtype.kind not in 'iu':
        raise ValueError(f'Expected integer {name}')
    return a.astype(np.int64, copy=True)


class TetRVE:
    """One physical representative of each grain, possibly outside the repeat box.

    Element connectivity uses zero-based node rows. Each tetrahedron has a
    positive physical grain ID. The phase map is keyed by these IDs. For a
    periodic patch, master and shifts include **all** nodes, even interior
    nodes mapping to themselves with zero shift.
    """

    def __init__(self, points, tets, grain_ids, domain, phases, orientations=None,
                 *, master=None, shifts=None, time=None, metadata=None):
        """Validate and store a native tetrahedral RVE.

        Parameters
        ----------
        points : array_like
            Point coordinates with xyz in the final dimension.
        tets : ndarray
            Zero-based tetrahedral connectivity with four nodes per element.
        grain_ids : array_like
            Grain ID of each tetrahedron.
        domain : Domain
            Simulation box with size, origin, length unit and periodicity.
        phases : dict
            Phase ID indexed by grain ID.
        orientations : OrientationAssignment, optional
            Grain orientations indexed by grain and phase ID.
        master : array_like, optional
            Representative node index for each periodic copy.
        shifts : ndarray, optional
            Integer lattice translations relative to the master nodes.
        time : float, optional
            Physical snapshot time.
        metadata : dict, optional
            Additional model metadata.

        Returns
        -------
        None
            Initializes the domain, mesh arrays, periodic correspondence, grain and phase
            data, orientations, result, volume cache and metadata.
        """
        self.domain = domain
        self.points = np.array(points, float, copy=True)
        self.tets = _index(tets, 'tetrahedral connectivity')
        self.grain_ids = _index(grain_ids, 'grain IDs')
        self.phases = dict(phases)
        self.orientations = orientations
        self.time = time
        self.metadata = dict(metadata or {})
        self.result = None
        self.microstructure = None
        self.labels = self.spacing = self.winding_ids = None
        if self.points.ndim != 2 or self.tets.ndim != 2:
            raise ValueError('Expected two-dimensional points and tets')
        n = len(self.points)
        if (self.points.shape != (n, 3) or not np.isfinite(self.points).all()
                or not len(self.tets) or self.tets.shape != (len(self.tets), 4)
                or np.any(self.tets < 0) or np.any(self.tets >= n)
                or self.grain_ids.shape != (len(self.tets),) or np.any(self.grain_ids < 1)):
            raise ValueError('Invalid points, connectivity or grain IDs')
        if (set(self.phases) != set(self.grain_ids)
                or any(not isinstance(p, (int, np.integer)) or p < 0 for p in self.phases.values())):
            raise ValueError('Provide a nonnegative phase ID for each grain')
        if domain.periodic and (master is None or shifts is None):
            raise ValueError('Expected periodic master indices and shifts')
        self.master = np.arange(n) if master is None else _index(master, 'masters')
        self.shifts = np.zeros((n, 3), int) if shifts is None else _index(shifts, 'shifts')
        if (self.master.shape != (n,) or self.shifts.shape != (n, 3)
                or self.master.min() < 0 or self.master.max() >= n
                or np.any(self.master[self.master] != self.master)
                or (not domain.periodic and self.shifts.any())
                or not np.allclose(self.points-self.points[self.master],
                                   self.shifts*domain.size, atol=domain.size.max()*1e-10, rtol=0)):
            raise ValueError('Inconsistent node image correspondence')
        xyz = self.points[self.tets]
        self._volumes = np.linalg.det(xyz[:, 1:]-xyz[:, :1])/6
        if not np.all(self._volumes > 0):
            raise ValueError('Nonpositive tetrahedral volume')
        if not np.isclose(self._volumes.sum(), np.prod(domain.size), rtol=1e-9, atol=0):
            raise ValueError('Total tetrahedral volume differs from domain volume')
        if time is not None and (np.ndim(time) or np.asarray(time).dtype.kind not in 'iuf'
                                 or not np.isfinite(time)):
            raise ValueError('Expected finite time')
        for a in (self.points, self.tets, self.grain_ids, self.master, self.shifts):
            a.setflags(write=False)
        if orientations is not None:
            orientations.aligned(self.grain_table())

    def grain_table(self):
        """Integrate volume moments exactly with degree-two simplex quadrature.

        Returns
        -------
        GrainTable
            Grain IDs, phase IDs, volumes, centroids and covariance tensors.
        """
        ids, rows = np.unique(self.grain_ids, return_inverse=True)
        volumes = np.bincount(rows, weights=self._volumes)
        xyz = self.points[self.tets] - self.domain.origin
        centers = np.zeros((len(ids), 3))
        np.add.at(centers, rows, xyz.mean(axis=1)*self._volumes[:, None])
        centers /= volumes[:, None]
        relative = xyz - centers[rows, None]
        s = relative.sum(axis=1)
        second = np.einsum('nki,nkj->nij', relative, relative) + s[:, :, None]*s[:, None, :]
        cov = np.zeros((len(ids), 3, 3))
        np.add.at(cov, rows, second*self._volumes[:, None, None]/20)
        cov /= volumes[:, None, None]
        return GrainTable(ids, np.array([self.phases[g] for g in ids]), volumes,
                          centers+self.domain.origin, cov, self.domain.unit)

    def _faces(self, visible_ids=None):
        # Opposite the first, second, third and fourth nodes, wound outwards.
        """Enumerate the faces of the selected tetrahedra.

        Parameters
        ----------
        visible_ids : iterable, optional
            Grain IDs included in the visible subset.

        Returns
        -------
        tuple
            Oriented face indices and owning grain IDs before exterior filtering.
        """
        keep = (np.ones(len(self.tets), bool) if visible_ids is None
                else np.isin(self.grain_ids, list(visible_ids)))
        triangles = self.tets[keep][:, [[1,2,3], [0,3,2], [0,1,3], [0,2,1]]]
        return triangles.reshape(-1, 3), self.grain_ids[keep].repeat(4)

    def surface_faces(self, visible_ids):
        """Exterior of the selected whole-grain patch in physical coordinates.

        Parameters
        ----------
        visible_ids : iterable
            Grain IDs included in the visible subset.

        Returns
        -------
        tuple
            Exposed polygon coordinates and corresponding grain IDs.
        """
        tri, labels = self._faces(visible_ids)
        _, first, counts = np.unique(np.sort(tri, axis=1), axis=0, return_index=True,
                                     return_counts=True)
        outer = first[counts == 1]
        return self.points[tri[outer]], labels[outer]

    def contacts(self):
        """Sum areas per physical pair and translation of the second grain.

        Returns
        -------
        Contacts
            Grain pairs, interface areas and relative lattice shifts.
        """
        tri, labels = self._faces()
        # Pair translated facets by master IDs and relative node offsets.
        pending, areas = {}, {}
        for face, owner in zip(tri, labels):
            order = np.lexsort((*self.shifts[face].T, self.master[face]))
            nodes = face[order]
            shift = self.shifts[nodes[0]]
            key = (*self.master[nodes], *(self.shifts[nodes[1:]]-shift).ravel())
            if key not in pending:
                pending[key] = owner, shift
                continue
            other, previous = pending.pop(key)
            if owner == other:
                continue
            a, b, c = self.points[face]
            area = np.linalg.norm(np.cross(b-a, c-a))/2
            pair = ((other, owner, *(previous-shift)) if other < owner else
                    (owner, other, *(shift-previous)))
            areas[pair] = areas.get(pair, 0.)+area
        if self.domain.periodic and pending:
            raise ValueError('Unmatched periodic tetrahedral faces')
        entries = np.array(sorted(areas), dtype=int).reshape(-1, 5)
        return Contacts(entries[:, :2], np.array([areas[tuple(k)] for k in entries]),
                        entries[:, 2:])

    sample_labels = sample_labels

    def sample_grid(self, shape):
        """Sample a regular grid of physical cell centres in xyz order.

        Parameters
        ----------
        shape : array_like
            Numbers of grid cells along x, y and z.

        Returns
        -------
        ndarray
            Grain IDs at voxel centres in xyz order.
        """
        shape = _index(shape, 'grid shape')
        if shape.shape != (3,) or np.any(shape <= 0):
            raise ValueError('Expected three positive grid dimensions')
        axes = [o+(np.arange(n)+.5)*(s/n) for n, o, s in
                zip(shape, self.domain.origin, self.domain.size)]
        return self.sample_labels(np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1))

    def sampling_report(self, labels):
        """Quantify volume loss from a sampled grid against exact native moments.

        Parameters
        ----------
        labels : ndarray
            Full-domain sampled grain labels.

        Returns
        -------
        dict
            Native and sampled volumes with grain loss diagnostics.
        """
        grid = _index(labels, 'sampled labels')
        if grid.ndim != 3 or not grid.size or not set(np.unique(grid)) <= self.phases.keys():
            raise ValueError('Expected a nonempty 3D grid of known grain IDs')
        table = self.grain_table()
        volume = np.prod(self.domain.size)
        counts = np.bincount(np.searchsorted(table.ids, grid.ravel()), minlength=len(table.ids))
        sampled = counts * (volume/grid.size)
        lost = counts == 0
        residual = (sampled-table.volumes)/volume
        phase_errors = {int(p): float(residual[table.phase_ids == p].sum())
                        for p in np.unique(table.phase_ids)}
        return dict(grain_ids=table.ids, native_volumes=table.volumes, sampled_volumes=sampled,
                    lost_ids=table.ids[lost], lost_volume=float(table.volumes[lost].sum()),
                    phase_fraction_errors=phase_errors, tie_rule='smallest grain ID')

    def save(self, path):
        """Store numeric connectivity, orientation linkage and JSON metadata, no pickle.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file path.

        Returns
        -------
        Path
            Path to the saved mesh archive.
        """
        path = Path(path)
        ori = self.orientations
        ids = np.unique(self.grain_ids)
        data = dict(version=1, unit=self.domain.unit, periodic=bool(self.domain.periodic),
                    time=self.time, metadata=self.metadata,
                    angle_unit=None if ori is None else ori.unit)
        fields = {} if ori is None else dict(euler=ori.aligned(self.grain_table()))
        metadata = json.dumps(data, allow_nan=False, default=_json_value)
        with path.open('wb') as stream:
            np.savez_compressed(stream, metadata=metadata,
                                points=self.points, tets=self.tets, grain_ids=self.grain_ids,
                                ids=ids, phase_ids=np.array([self.phases[i] for i in ids]),
                                size=self.domain.size, origin=self.domain.origin,
                                master=self.master, shifts=self.shifts, **fields)
        return path


def load(path):
    """Reload a v1 native model without generating or morphing any geometry.

    Parameters
    ----------
    path : str or pathlib.Path
        Source NumPy model archive.

    Returns
    -------
    TetRVE
        Restored native mesh with its stored metadata.
    """
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data['metadata'].item())
        if info['version'] != 1:
            raise ValueError('Unsupported tet archive version')
        domain = Domain(data['size'], data['origin'], info['unit'], info['periodic'])
        phases = dict(zip(data['ids'], data['phase_ids']))
        ori = None
        if info['angle_unit'] is not None:
            ori = OrientationAssignment(data['ids'], data['phase_ids'], data['euler'],
                                        info['angle_unit'])
        return TetRVE(data['points'], data['tets'], data['grain_ids'], domain, phases, ori,
                      master=data['master'], shifts=data['shifts'], time=info['time'],
                      metadata=info['metadata'])
