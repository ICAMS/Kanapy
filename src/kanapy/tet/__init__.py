"""Conforming FEM meshes with independent whole-grain sampling and archive I/O."""
from dataclasses import asdict, dataclass

import numpy as np

from .model import TetRVE, load
from .gmsh import refine, write_gmsh
from .gmsh_import import read_gmsh
from .gb_abaqus import write_abaqus

__all__ = ['TetRVE', 'load', 'generate', 'refine', 'Options', 'from_morph', 'write_gmsh',
           'read_gmsh', 'write_abaqus']


@dataclass(frozen=True)
class Options:
    """Single-phase cubic BCC morphing controls. Shifts are fractions of pitch."""
    n_grains: int | None = None
    phase_id: int = 0
    max_steps: int = 60
    size_variance: float = 0.
    sublattice_offset: tuple = (0., 0., 0.)
    count_tolerance: float = .05
    shape: float = .6
    min_det_ratio: float = .08
    tet_quality_weight: float = 4.
    prolate_weight: float | None = None
    minor_axis_weight: float = .5
    out_of_plane_weight: float = .5
    anisotropy: float = 0.
    center_wave: float = 0.
    center_jitter: float = 0.


def from_morph(result, domain, phases, orientations=None, *, time=None, metadata=None):
    """Adapt a legacy MorphResult, retaining fixed anchors as physical nodes.

    Parameters
    ----------
    result : MorphResult
        Grain-boundary mesh, fixed anchors and optimization history.
    domain : Domain
        Simulation box with size, origin, length unit and periodicity.
    phases : dict
        Phase ID indexed by grain ID.
    orientations : OrientationAssignment, optional
        Grain orientations indexed by grain and phase ID.
    time : float, optional
        Physical time associated with the model.
    metadata : dict, optional
        Additional model provenance.

    Returns
    -------
    TetRVE
        Native finite element model retaining the morph result.
    """
    from .gb_morphing import star_tets

    mesh = result.mesh
    if not np.array_equal(domain.size, mesh.box_size) or domain.periodic != (mesh.periodic is not None):
        raise ValueError('Morph mesh and domain differ')
    points, tets, ids = star_tets(mesh, result.anchors)
    master = np.arange(len(points))
    shifts = np.zeros(points.shape, dtype=int)
    if domain.periodic:
        n = len(mesh.periodic.master)
        master[:n] = mesh.periodic.master
        shifts[:n] = mesh.periodic.shifts
    model = TetRVE(points+domain.origin, tets, ids, domain, phases, orientations,
                   master=master, shifts=shifts, time=time, metadata=metadata)
    model.result = result
    return model


def generate(target, *, domain, options=None, seed=0):
    """Generate a cubic single-phase RVE using the statistical GB solver.

    Parameters
    ----------
    target : dict or MicrostructureParameters
        Native target dictionary or validated grain statistics.
    domain : Domain
        Simulation box with size, origin, length unit and periodicity.
    options : Options, optional
        Tetrahedral initialization and optimization controls.
    seed : int, optional
        Seed controlling the random sequence.

    Returns
    -------
    TetRVE
        Conforming mesh with grain ownership, generation metadata and solver history.
    """
    from ..analysis.parameters import MicrostructureParameters
    if isinstance(target, MicrostructureParameters):
        target = target.to_target()
    from .gb_morphing import bcc_mesh, morph
    from ..analysis.grain_statistics import estimate_count

    if options is None:
        options = Options()
    if not isinstance(options, Options):
        raise TypeError('Expected kanapy.tet.Options')
    if not np.all(domain.size == domain.size[0]):
        raise ValueError('BCC generation currently requires a cubic domain')
    if domain.unit != target['provenance']['length_unit']:
        raise ValueError('Different target and domain length units')
    length = domain.size[0]
    n = estimate_count(target, length) if options.n_grains is None else options.n_grains
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError('Expected a positive integer grain count')
    initial = bcc_mesh(n, length, seed=seed, periodic=domain.periodic,
                       sublattice_offset=options.sublattice_offset,
                       size_variance=options.size_variance, count_tolerance=options.count_tolerance,
                       target=target, anisotropy=options.anisotropy, center_wave=options.center_wave,
                       center_jitter=options.center_jitter)
    # A nonzero depth exponent explicitly requests unequal transverse axes.
    prolate = options.prolate_weight
    if prolate is None:
        prolate = .3 if ('axis_lengths' not in target and
                         target['provenance'].get('depth_power', 0.) == 0) else 0.
    result = morph(initial, target, weights=(1., 1., .05), bending=.2,
                   max_steps=options.max_steps, shape=options.shape,
                   min_det_ratio=options.min_det_ratio, tet_quality_weight=options.tet_quality_weight,
                   prolate_weight=prolate, minor_axis_weight=options.minor_axis_weight,
                   out_of_plane_weight=options.out_of_plane_weight)
    metadata = dict(target=target, options=dict(asdict(options), prolate_weight=prolate),
                    seed=seed, status=result.status,
                    steps=len(result.history)-1)
    phases = dict.fromkeys(initial.grain_ids, options.phase_id)
    return from_morph(result, domain, phases, time=0., metadata=metadata)
