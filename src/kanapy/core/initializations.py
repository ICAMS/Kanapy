"""
Classes for RVE and mesh initialization

Authors: Mahesh Prassad, Abhishek Biswas, Alexander Hartmaier
Ruhr University Bochum, Germany

March 2024
"""
import json
import os
import numpy as np
import logging
import itertools
from copy import deepcopy
from .units import normalize_length_unit
from scipy.stats import lognorm, vonmises
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence, Union


def validate_matrix_mapping(mapping):
    """Reject obsolete or conflicting GRAIN0 mappings without renumbering data.

    Parameters
    ----------
    mapping : dict
        Grain ID to phase index mapping.

    Returns
    -------
    None
        Successful validation leaves the inputs unchanged.
    """
    if mapping and 0 in mapping:
        if mapping[0] != 0:
            raise ValueError('GRAIN0 must belong to matrix PHASE0; migrate legacy phase IDs and material lists.')
        if any(gid != 0 and pid == 0 for gid, pid in mapping.items()):
            raise ValueError('Matrix PHASE0 may only contain GRAIN0.')


def normalize_phase_descriptors(descriptors, *, validate=False):
    """Copy descriptors and reserve phase 0 for an optional grain-free matrix.

    ``Grain type: Matrix`` marks an explicit matrix descriptor, which is moved
    to index 0. Other phases retain their relative order. A single grain phase
    with fraction below one retains the legacy implicit matrix convention.
    Phase numbers are the resulting zero-based list indices.

    Parameters
    ----------
    descriptors : iterable
        Phase descriptors in the requested phase order.
    validate : bool, optional
        Check phase fractions and matrix constraints.

    Returns
    -------
    list
        Copied descriptors in canonical phase order with phase numbers.
    """
    stats = deepcopy([descriptors] if isinstance(descriptors, Mapping) else list(descriptors))
    if not stats:
        raise ValueError('At least one phase descriptor is required.')
    matrices = [i for i, d in enumerate(stats) if d.get('Grain type') == 'Matrix']
    if len(matrices) > 1 or (matrices and len(stats) == 1):
        raise ValueError('Define at most one matrix and at least one grain-bearing phase.')
    if matrices:
        matrix = stats.pop(matrices[0])
        stats.insert(0, matrix)
    elif len(stats) == 1:
        vf = stats[0].get('Phase', {}).get('Volume fraction', 1.0)
        if isinstance(vf, (int, float)) and 0 < vf < 1:
            stats.insert(0, {'Grain type': 'Matrix',
                          'Phase': {'Name': 'Matrix', 'Volume fraction': 1.0 - vf}})
    # The matrix has no grain-size descriptor, but the first descriptor must
    # carry global geometry and simulation settings. Do not copy alloy selectors.
    if stats[0].get('Grain type') == 'Matrix':
        for key in ('RVE', 'Simulation'):
            if key not in stats[0]:
                provider = next((d[key] for d in stats[1:] if key in d), None)
                if provider is not None:
                    stats[0][key] = deepcopy(provider)
                    if key == 'RVE':
                        stats[0][key].pop('ialloy', None)
    fractions = []
    for ip, desc in enumerate(stats):
        phase = desc.setdefault('Phase', {'Name': f'Phase_{ip}'})
        phase['Number'] = ip
        vf = phase.get('Volume fraction', 1.0 - sum(fractions))
        phase['Volume fraction'] = vf
        if validate:
            if not isinstance(vf, (int, float)) or not np.isfinite(vf) or vf < 0:
                raise ValueError('Phase volume fractions must be finite and nonnegative.')
        fractions.append(vf)
    if validate:
        total = sum(fractions)
        if total > 1 and not np.isclose(total, 1):
            raise ValueError(f'Sum of all phase fractions exceeds 1: {fractions}')
        if not np.isclose(total, 1):
            raise ValueError('Phase volume fractions must sum to 1.')
        if any(d.get('Grain type') == 'Matrix' and not 0 < fractions[i] < 1
               for i, d in enumerate(stats)):
            raise ValueError('Matrix volume fraction must be between 0 and 1.')
    return stats


def stat_names(legacy: bool = False) -> tuple[str, str, str, str]:
    """
    Return standardized names for statistical descriptors

    Parameters
    ----------
    legacy : bool, optional
      If True, use legacy naming convention ('std', 'offs', 'mean', 'kappa');
      otherwise, use current naming convention ('sig', 'loc', 'scale', 'kappa').

    Returns
    -------
    sig : str
      Name for the standard deviation descriptor
    loc : str
      Name for the location descriptor
    scale : str
      Name for the scale/mean descriptor
    kappa : str
      Name for the kappa/shape parameter
    """
    if legacy:
        sig = 'std'
        loc = 'offs'
        scale = 'mean'
        kappa = 'kappa'
    else:
        sig = 'sig'
        loc = 'loc'
        scale = 'scale'
        kappa = 'kappa'
    return sig, loc, scale, kappa


class RVE_creator(object):
    """
    Creates an RVE based on user-defined statistics

    Generates ellipsoid size distribution (Log-normal) based on user-defined statistics.
    Particle, RVE and simulation data are written as JSON files in a folder in the current working
    directory for later access.

    Parameters
    ----------
    stats_dicts : list of dict
        List of dictionaries containing microstructure descriptors for each phase
    nsteps : int, optional
        Maximum number of steps for packing simulation (default is 1000)
    from_voxels : bool, optional
        If True, RVE is created from voxel input (default is False)
    poly : object, optional
        Optional polygon object for particle generation

    Attributes
    ----------
    packing_steps : int
        Max number of steps for packing simulation
    size : tuple of float
        Side lengths of the RVE along Cartesian axes
    dim : tuple of int
        Number of voxels along Cartesian axes
    periodic : bool
        Whether the RVE is periodic
    units : str
        Output length units: "µm", "um", "mm", or "m"
    nparticles : list of int
        Number of particles for each phase
    particle_data : list of dict
        Statistical particle data for each phase
    phase_names : list of str
        Names of phases
    phase_vf : list of float
        Volume fractions of each phase
    ialloy : list of int
        Alloy numbers for ICAMS CP-UMAT

    Notes
    -----
    1. Input parameters provided by the user in the input file are:
       - Standard deviation for ellipsoid equivalent diameter (Log-normal or Normal distribution)
       - Mean value of ellipsoid equivalent diameter (Log-normal or Normal distribution)
       - Minimum and Maximum cut-offs for ellipsoid equivalent diameters
       - Mean value for aspect ratio
       - Mean value for ellipsoid tilt angles (Normal distribution)
       - Side dimension of the RVE
       - Discretization along the RVE sides

    2. Data written in output files include:
       - Ellipsoid attributes: Major, Minor, Equivalent diameters and tilt angle
       - RVE attributes: size, number of voxels, voxel resolution
       - Simulation attributes: periodicity and output length units (µm, um, mm, or m) for ABAQUS .inp file
    """

    def __init__(
            self,
            stats_dicts: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
            nsteps: int = 1000,
            from_voxels: bool = False,
            poly: Optional[Any] = None) -> None:

        """Configure the simulation volume and phase populations.

        Parameters
        ----------
        stats_dicts : list
            Phase descriptors including grid and simulation settings.
        nsteps : int, optional
            Packing time step budget.
        from_voxels : bool, optional
            Initialize geometry without sampling particles.
        poly : object, optional
            Optional particle polygon data.

        Returns
        -------
        None
            Sets RVE dimensions, units, periodicity, phase properties, packing settings and
            particle data.
        """
        def init_particles(ip):
            """
            Initialize particle data for a given phase using statistical descriptors

            Parameters
            ----------
            ip : int
                Index of the phase for which particles are being initialized

            Returns
            -------
            pdict : dict
                Dictionary containing particle information for the phase, including number,
                equivalent diameters, aspect ratios, tilt angles, and major/minor axes lengths

            Notes
            -----
            - Uses gen_data_basic to generate particle numbers and equivalent diameters
            - Uses gen_data_elong to generate aspect ratios and tilt angles for elongated grains
            - Ensures voxel sizes are cubic and sufficient to voxelate the smallest grain
            - Raises ValueError if RVE volume is too small, voxel size is too large, or cutoff ranges are too narrow
            - Handles legacy and modern descriptor naming conventions
            - Supports free-form grain generation if the 'Free' grain type is specified
            """

            def gen_data_basic(pdict):
                """
                Computes the number of particles according to the equivalent diameter distribution
                and initializes a particle ensemble with individual diameters approximating
                a log-normal distribution.

                Parameters
                ----------
                pdict : dict
                    Dictionary containing phase index ('Phase') and grain type information ('Type')
                    for which particles are being generated.

                Returns
                -------
                pdict : dict
                    Updated dictionary including:
                      Number : int
                        Total number of particles generated for the phase
                      Equivalent_diameter : list of float
                        List of individual particle diameters according to the log-normal distribution

                Notes
                -----
                - Ensures voxel sizes are cubic and sufficient to voxelate the smallest grain.
                  - Raises ValueError if RVE volume is too small or voxel size is larger than the minimum grain size.
                  - Issues warnings if voxelation may be poor or if large grains appear in a periodic RVE.
                  - Uses rounding to keep total particle volume consistent with volume fraction.

                Updates particle counts and equivalent diameters in the particle dictionary.
                """
                # Compute the Log-normal CDF according to parameters for equiv. diameter distrib.
                xaxis = np.linspace(0.1, 200, 1000)
                ycdf = lognorm.cdf(xaxis, s=sig_ED, loc=loc_ED, scale=scale_ED)

                # Get the mean value for each pair of neighboring points as centers of bins
                xaxis = np.vstack([xaxis[1:], xaxis[:-1]]).mean(axis=0)

                # Based on the cutoff specified, get the restricted distribution
                index_array = np.where((xaxis >= dia_cutoff_min) & (xaxis <= dia_cutoff_max))
                eq_Dia = xaxis[index_array]  # Selected diameters within the cutoff

                # Compute the number fractions and extract them based on the cut-off
                number_fraction = np.ediff1d(ycdf)  # better use lognorm.pdf
                numFra_Dia = number_fraction[index_array]

                # Volume of each ellipsoid
                volume_array = (4 / 3) * np.pi * (0.5 * eq_Dia) ** 3

                # Volume fraction for each ellipsoid
                individualK = np.multiply(numFra_Dia, volume_array)
                K = individualK / np.sum(individualK)

                # Total number of ellipsoids for packing density given by volume fraction
                ip = pdict['Phase']
                num_f = np.divide(K * phase_vf[ip] * np.prod(self.size), volume_array)
                """print(f'Particle numbers: {num_f}')
                print(f'Total volume of particles: {np.sum(np.multiply(num_f, volume_array))}')"""
                # Rounding particle numbers to integer values keeping total volume constant
                num = np.zeros(len(num_f), dtype=int)
                rest = 0.0
                for i, val in enumerate(num_f):
                    v1 = np.rint(val).astype(int)
                    rest += v1 - val
                    if abs(rest) > 1.0:
                        sr = np.sign(rest).astype(int)
                        rest -= sr
                        v1 -= sr
                    num[i] = v1
                """print(f'Volume after rounding: {np.sum(np.multiply(num, volume_array))}')
                print(f'Particle numbers: {num}')
                print(f'Phase volume fraction: {phase_vf[ip]}')"""

                # Duplicate the diameter values
                eq_Dia = np.repeat(eq_Dia, num)

                return finish_sizes(pdict, eq_Dia)

            def finish_sizes(pdict, eq_Dia):
                """Apply the same physical resolution checks to supplied particle sizes.

                Parameters
                ----------
                pdict : dict
                    Particle record for the current phase.
                eq_Dia : array_like
                    Sampled equivalent diameters in physical length units.

                Returns
                -------
                dict
                    Same record with the particle count and equivalent diameters.

                Notes
                -----
                Updates particle counts and equivalent diameters in the particle dictionary.
                """
                totalEllipsoids = len(eq_Dia)
                # Raise value error in case the RVE side length is too small to fit grains inside.
                if len(eq_Dia) == 0:
                    raise ValueError(
                        'RVE volume too small to fit grains inside, please increase the RVE side length (or) ' +
                        'decrease the mean size for diameters!')

                # Voxel resolution : Smallest dimension of the smallest ellipsoid should contain at least 3 voxels
                voxel_size = np.divide(self.size, self.dim)

                # raise value error if voxel sizes along the 3 directions are not equal
                dif1 = np.abs(voxel_size[0] - voxel_size[1])
                dif2 = np.abs(voxel_size[1] - voxel_size[2])
                dif3 = np.abs(voxel_size[2] - voxel_size[0])
                if (dif1 > 1.e-5) or (dif2 > 1.e-5) or (dif3 > 1.e-5):
                    raise ValueError('Voxels are not cubic, voxel sizes must be identical in all directions.')

                # raise value error in case the grains are not voxelated well
                if voxel_size[0] >= np.amin(eq_Dia) / 3.:
                    logging.warning(" ")
                    logging.warning(f"    Grains with minimum size {np.amin(eq_Dia)} will not be voxelated well!")
                    logging.warning(f"    Voxel size is {voxel_size[0]}")
                    logging.warning("    Consider increasing the voxel numbers (OR) decreasing the RVE side lengths\n")
                    if voxel_size[0] > np.amin(eq_Dia):
                        raise ValueError(' Voxel size larger than minimum grain size.')

                # raise warning if large grain occur in periodic box
                if np.amax(eq_Dia) >= self.size[0] * 0.5 and self.periodic:
                    logging.warning("\n")
                    logging.warning("    Periodic box with grains larger than half of box width.")
                    logging.warning("    Check grain RVE carefully.")

                print(f'    Analyzed statistical data for phase {phase_names[-1]} ({ip})')
                print(f'    Total number of particles  = {totalEllipsoids}')
                pdict['Number'] = totalEllipsoids
                pdict['Equivalent_diameter'] = list(eq_Dia)
                return pdict

            def gen_data_elong(pdict):
                """
                Generate tilt angles and aspect ratios for elongated particles, and compute
                corresponding major and minor axes lengths.

                Parameters
                ----------
                pdict : dict
                    Dictionary containing particle information, including number and equivalent diameters.

                Returns
                -------
                pdict : dict
                    Updated dictionary including 'Major_diameter', 'Minor_diameter1', 'Minor_diameter2',
                    and 'Tilt angle' for each particle.

                Notes
                -----
                Adds major and minor dimensions and tilt angles to the particle dictionary.
                """
                # Tilt angle statistics
                # Sample from Normal distribution: It takes mean and std of normal distribution
                tilt_angle = []
                num = pdict['Number']
                iter = 0
                while num > 0:
                    tilt = vonmises.rvs(kappa, loc=loc_ori, size=num)
                    index_array = np.where((tilt >= ori_cutoff_min) & (tilt <= ori_cutoff_max))
                    TA = tilt[index_array].tolist()
                    tilt_angle.extend(TA)
                    num = pdict['Number'] - len(tilt_angle)
                    iter += 1
                    if iter > 10000:
                        raise StopIteration('Iteration for tilt angles did not converge in 10000 iterations.'
                                            'Increase cutoff range to assure proper generation of particles.')

                # Aspect ratio statistics
                # Sample from lognormal or gamma distribution:
                # it takes mean, std and scale of the underlying normal distribution
                finalAR = []
                num = pdict['Number']
                iter = 0
                while num > 0:
                    ar = lognorm.rvs(sig_AR, loc=loc_AR, scale=scale_AR, size=num)
                    index_array = np.where((ar >= ar_cutoff_min) & (ar <= ar_cutoff_max))
                    AR = ar[index_array].tolist()
                    finalAR.extend(AR)
                    num = pdict['Number'] - len(finalAR)
                    iter += 1
                    if iter > 10000:
                        raise StopIteration('Iteration for aspect ratios did not converge in 10000 iterations.'
                                            'Increase cutoff range to assure proper generation of particles.')
                finalAR = np.array(finalAR)

                # Calculate the major, minor axes lengths for particles using:
                # (4/3)*pi*(r**3) = (4/3)*pi*(a*b*c) & b=c & a=AR*b
                minDia = pdict['Equivalent_diameter'] / finalAR ** (1 / 3)  # Minor axis length
                majDia = minDia * finalAR  # Major axis length
                minDia2 = minDia.copy()  # Minor2 axis length (assuming rotational shape)

                # Add data to dictionary to store the data generated
                pdict['Major_diameter'] = list(majDia)
                pdict['Minor_diameter1'] = list(minDia)
                pdict['Minor_diameter2'] = list(minDia2)
                pdict['Tilt angle'] = list(tilt_angle)
                return pdict

            if 'Principal diameters' in stats:
                major, minor, depth = np.asarray(stats['Principal diameters'], float).T
                diameters = np.cbrt(major*minor*depth)
                return finish_sizes({'Type': 'Elongated', 'Phase': ip,
                                     'Major_diameter': major.tolist(),
                                     'Minor_diameter1': minor.tolist(),
                                     'Minor_diameter2': depth.tolist(),
                                     'Tilt angle': stats['Sampled tilts']}, diameters)

            # start of particle initialization
            # analyze information on grains in "stats" dictionary from outer scope
            # 1. Attributes for equivalent diameter
            if 'mean' in stats['Equivalent diameter'].keys():
                # load legacy names to ensure compatibility with previous versions
                sig, loc, scale, kappa = stat_names(legacy=True)
                logging.warning('Keys for descriptor parameters have changed.\n' +
                                'Please exchange std->sig, offs->loc, mean->scale')
            else:
                sig, loc, scale, kappa = stat_names(legacy=False)
            sig_ED = stats["Equivalent diameter"][sig]
            scale_ED = stats["Equivalent diameter"][scale]
            if loc in stats["Equivalent diameter"].keys():
                loc_ED = stats["Equivalent diameter"][loc]
            else:
                loc_ED = 0.0

            dia_cutoff_min = stats["Equivalent diameter"]["cutoff_min"]
            dia_cutoff_max = stats["Equivalent diameter"]["cutoff_max"]
            if dia_cutoff_min / dia_cutoff_max > 0.75:
                raise ValueError('Min/Max values for cutoffs of equiavalent diameter are too close: ' +
                                 f'Max: {dia_cutoff_max}, Min: {dia_cutoff_min}')
            # generate dict for basic particle data: number of particles and equiv. diameters
            pdict = gen_data_basic(dict({'Type': stats["Grain type"], 'Phase': ip}))

            # 2. Additional attributes for elongated or freely-defined grains
            if stats["Grain type"] == "Elongated":
                # Extract descriptors for aspect ratio distrib. from dict
                sig_AR = stats["Aspect ratio"][sig]
                scale_AR = stats["Aspect ratio"][scale]
                if loc in stats["Aspect ratio"].keys():
                    loc_AR = stats["Aspect ratio"][loc]
                else:
                    loc_AR = 0.0
                ar_cutoff_min = stats["Aspect ratio"]["cutoff_min"]
                ar_cutoff_max = stats["Aspect ratio"]["cutoff_max"]
                if ar_cutoff_min / ar_cutoff_max > 0.75:
                    raise ValueError('Min/Max values for cutoffs of aspect ratio are too close: ' +
                                     f'Max: {ar_cutoff_max}, Min: {ar_cutoff_min}')

                # Extract grain tilt angle statistics info from dict
                kappa = stats["Tilt angle"][kappa]
                loc_ori = stats["Tilt angle"][loc]
                ori_cutoff_min = stats["Tilt angle"]["cutoff_min"]
                ori_cutoff_max = stats["Tilt angle"]["cutoff_max"]
                if ori_cutoff_min / ori_cutoff_max > 0.75:
                    raise ValueError('Min/Max values for cutoffs of orientation of tilt axis are too close: ' +
                                     f'Max: {ori_cutoff_max}, Min: {ori_cutoff_min}')
                # Add attributes for elongated particle to dictionary
                pdict = gen_data_elong(pdict)
            elif stats["Grain type"] == "Free":
                try:
                    from kanapy.triple_surface import gen_data_free
                except:
                    raise ModuleNotFoundError('Free grain definitions are not available '
                                              'in the public version of Kanapy.')
                # Add attributes for elongated particle to dictionary
                pdict = gen_data_free(pdict, stats)
                return pdict
            return pdict

        stats_dicts = normalize_phase_descriptors(stats_dicts, validate=True)
        self.matrix_phase = 0 if any(d.get("Grain type") == "Matrix" for d in stats_dicts) else None

        # Start RVE generation
        if from_voxels:
            print('Creating an RVE from voxel input')
        else:
            print('Creating an RVE based on user defined statistics')
        # declare attributes of RVE object
        self.packing_steps = nsteps  # max number of steps for packing simulation
        self.size = None  # tuple of lengths along Cartesian axes
        self.dim = None  # tuple of number of voxels along Cartesian axes
        self.periodic = None  # Boolean for periodicity of RVE
        self.units = None  # Output length units: "µm", "um", "mm", or "m"
        self.ialloy = None  # Number of alloy in ICAMS CP-UMAT
        phase_names = []  # list of names of phases
        phase_vf = []  # list of volume fractions of phases
        ialloy = []
        if from_voxels:
            self.particle_data = None
            self.nparticles = None
        else:
            self.particle_data = []  # list of cits for statistical particle data for each grains
            self.nparticles = []  # List of article numbers for each phase

        # extract data from descriptors of individual phases
        for ip, stats in enumerate(stats_dicts):
            # Extract RVE side lengths and voxel numbers, must be provided for phase 0
            if 'RVE' in stats.keys():
                size = (stats["RVE"]["sideX"],
                        stats["RVE"]["sideY"],
                        stats["RVE"]["sideZ"])
                nvox = (int(stats["RVE"]["Nx"]),
                        int(stats["RVE"]["Ny"]),
                        int(stats["RVE"]["Nz"]))
                if self.size is None:
                    self.size = size
                else:
                    if self.size != size:
                        logging.warning(f'Conflicting RVE sizes in descriptors: {self.size}, {size}.' +
                                        'Using first value.')
                if self.dim is None:
                    self.dim = nvox
                else:
                    if self.dim != nvox:
                        logging.warning(f'Conflicting RVE voxel dimensions in descriptors: {self.dim}, {nvox}.' +
                                        'Using first value.')
            elif ip == 0:
                raise ValueError('RVE properties must be specified in descriptors for first phase.')

            ialloy.append(stats.get('RVE', {}).get('ialloy'))

            # Extract other simulation attributes, must be specified for phase 0
            if "Simulation" in stats.keys():
                peri = stats["Simulation"]["periodicity"]
                if type(peri) is bool:
                    periodic = peri
                else:
                    periodic = True if peri == 'True' else False
                if self.periodic is None:
                    self.periodic = periodic
                elif self.periodic != periodic:
                    logging.warning(f'Inconsistent values for periodicity. Using periodicity: {self.periodic}.')
                units = normalize_length_unit(stats["Simulation"]["output_units"])
                if self.units is None:
                    self.units = units
                elif self.units != units:
                    logging.warning(f'Inconsistent values for units. Using units: {self.units}.')
            elif ip == 0:
                raise ValueError('Simulation attributes must be specified in descriptors for first phase.')

            # Extract phase information
            if "Phase" in stats.keys():
                phase_names.append(stats["Phase"]["Name"])
                phase_vf.append(stats["Phase"]["Volume fraction"])
            else:
                phase_names.append(f'Phase_{ip}')
                phase_vf.append(1. - np.sum(phase_vf))  # volume fraction can only be unspecified for last phase
            if np.sum(phase_vf) > 1. and not np.isclose(np.sum(phase_vf), 1.):
                raise ValueError(f"Sum of all phase fractions exceeds 1: {phase_vf}")

            # Extract grains shape attributes to initialize particles
            if not from_voxels:
                if stats.get("Grain type") == "Matrix" or phase_vf[ip] == 0:
                    self.nparticles.append(0)
                    continue
                if stats["Grain type"] not in ["Elongated", "Equiaxed", "Free"]:
                    raise ValueError('The value for "Grain type" must be either "Equiaxed" or "Elongated".')
                part_dict = init_particles(ip)
                self.particle_data.append(part_dict)
                self.nparticles.append(part_dict['Number'])
        print('  RVE characteristics:')
        print(f'    RVE side lengths (X, Y, Z) = {self.size} ({self.units})')
        print(f'    Number of voxels (X, Y, Z) = {self.dim}')
        print(f'    Voxel resolution (X, Y, Z) = {np.divide(self.size, self.dim).round(4)}' +
              f'({self.units})')
        print(f'    Total number of voxels     = {np.prod(self.dim)}\n')
        print('\nConsidered phases (volume fraction): ')
        for ip, name in enumerate(phase_names):
            print(f'{ip}: {name} ({phase_vf[ip] * 100.}%)')
        print('\n')
        self.phase_names = phase_names
        self.phase_vf = phase_vf
        if any(value is not None for value in ialloy):
            self.ialloy = ialloy
        return


class mesh_creator(object):
    """
    Create a mesh object for voxel-based microstructure representation

    Parameters
    ----------
    dim : tuple of int
        3-tuple representing the number of voxels along each Cartesian direction

    Attributes
    ----------
    dim : tuple of int
        Dimension tuple: number of voxels in each Cartesian direction
    nvox : int
        Total number of voxels
    phases : ndarray
        Field data storing phase numbers for each voxel
    grains : ndarray
        Field data storing grain numbers for each voxel
    voxel_dict : dict
        Dictionary mapping voxel number to associated nodes
    grain_dict : dict
        Dictionary mapping grain number to associated voxels
    grain_phase_dict : dict
        Dictionary storing phase per grain
    grain_ori_dict : dict
        Dictionary storing orientation per grain
    vox_center_dict : dict
        Dictionary storing center coordinates of each voxel
    nodes : ndarray
        Array of nodal positions
    nodes_smooth : ndarray
        Array of nodal positions after smoothing grain boundaries
    prec_vf_voxels : float
        Actual volume fraction of precipitates in voxelated structure

    Notes
    -----
    - Raises ValueError if dim is not a 3-tuple
    - Initializes data structures to store mesh, grains, phases, and nodes
    - voxel_dict is initialized as defaultdict(list) to store node lists per voxel
    """
    def __init__(self, dim: Sequence[int]) -> None:

        """Initialize storage for a structured hexahedral mesh.

        Parameters
        ----------
        dim : array_like
            Voxel counts in x, y and z.

        Returns
        -------
        None
            Sets the grid dimensions and initializes node, voxel, grain, phase and orientation
            storage.
        """
        if not (type(dim) is tuple and len(dim) == 3):
            raise ValueError(f"Dimension dim must be a 3-tuple, not {type(dim)}, {dim}")
        self.dim = dim  # dimension tuple: number of voxels in each Cartesian direction
        self.nvox = np.prod(dim)  # number of voxels
        self.grains = None
        self.phases = None
        self.grain_dict = dict()  # voxels assigned to each grain (key: grain number:int)
        self.grain_phase_dict = None  # phases per grain (key: grain number:int)
        self.grain_ori_dict = None  # orientations per grain (key: grain number:int)
        self.voxel_dict = defaultdict(list)  # dictionary to store list of node ids for each element
        self.vox_center_dict = dict()  # dictionary to store center of each voxel as 3-tupel
        self.nodes = None  # array of nodal positions
        self.nodes_smooth = None  # array of nodal positions after smoothening grain boundaries
        self.prec_vf_voxels = None  # actual volume fraction of precipitates in voxelated structure
        return

    def get_ind(self, addr: Sequence[int]) -> int:
        """
        Convert a voxel address to a flat array index

        Parameters
        ----------
        addr : int or tuple of int
            Address of the voxel. Can be a single integer index or a 3-tuple (i, j, k)
            representing voxel coordinates along each Cartesian axis

        Returns
        -------
        ind : int or None
            Flattened array index corresponding to the voxel address.
            Returns None if addr is None, returns addr unchanged if addr is an empty list

        Notes
        -----
        - Assumes row-major ordering: index = i*dim[1]*dim[2] + j*dim[1] + k
        - Raises ValueError if addr is not a single integer or a 3-tuple
        """
        if addr is None:
            ind = None
        elif len(addr) == 0:
            ind = addr
        elif len(addr) == 3:
            ind = addr[0] * self.dim[1] * self.dim[2] + addr[1] * self.dim[1] + addr[2]
        else:
            raise ValueError(f"Address must be a single int or a 3-tuple, not {type(addr)}, {addr}.")
        return ind

    def create_voxels(self, sim_box: Any) -> None:
        """
        Generate voxels and nodes inside the defined RVE (simulation box)

        Parameters
        ----------
        sim_box : entities.Cuboid
            Simulation box object representing the RVE dimensions

        Returns
        -------
        None
            Populates the mesh_creator object with:
            - nodes : ndarray
                Array of nodal coordinates
            - voxel_dict : dict
                Dictionary mapping voxel ID to list of node IDs
            - vox_center_dict : dict
                Dictionary mapping voxel ID to center coordinates

        Notes
        -----
        - Nodes are generated along Cartesian axes with spacing defined by dim
        - Voxel centers are computed as midpoint of voxel corners
        - 8-node hexahedral (C3D8) element connectivity is maintained
        - Duplicate nodes are avoided using verticesDict
        """
        print('    Generating voxels inside RVE')
        # generate nodes of all voxels from RVE side dimensions
        lim_minX, lim_maxX = sim_box.left, sim_box.right
        lim_minY, lim_maxY = sim_box.top, sim_box.bottom
        lim_minZ, lim_maxZ = sim_box.front, sim_box.back  # define the cuboidal RVE limits

        # generate points within these limits
        pointsX = np.linspace(lim_minX, lim_maxX, num=self.dim[0] + 1, endpoint=True)
        pointsY = np.linspace(lim_minY, lim_maxY, num=self.dim[1] + 1, endpoint=True)
        pointsZ = np.linspace(lim_minZ, lim_maxZ, num=self.dim[2] + 1, endpoint=True)

        # duplicate neighbouring points
        pointsX_dup = [(first, second) for first, second in zip(pointsX, pointsX[1:])]
        pointsY_dup = [(first, second) for first, second in zip(pointsY, pointsY[1:])]
        pointsZ_dup = [(first, second) for first, second in zip(pointsZ, pointsZ[1:])]

        verticesDict = {}  # dictionary to store vertices
        node_count = 0
        elmt_count = 0
        # loop over the duplicate pairs
        for (mi, ni), (mj, nj), (mk, nk) in itertools.product(pointsX_dup, pointsY_dup, pointsZ_dup):

            # Find the center of each voxel and update the center dictionary
            elmt_count += 1
            self.vox_center_dict[elmt_count] = (0.5 * (mi + ni), 0.5 * (mj + nj), 0.5 * (mk + nk))

            # group the 8 nodes of an element and update node & element dictionary accordingly
            # C3D8 element connectivity is maintained by this list (DON'T change this order)
            vertices = [(ni, mj, nk), (ni, mj, mk), (mi, mj, mk), (mi, mj, nk),
                        (ni, nj, nk), (ni, nj, mk), (mi, nj, mk), (mi, nj, nk)]

            for coo in vertices:
                if coo not in verticesDict.keys():
                    node_count += 1
                    verticesDict[coo] = node_count
                    self.voxel_dict[elmt_count].append(node_count)
                else:
                    self.voxel_dict[elmt_count].append(verticesDict[coo])

        # nodal positions array
        self.nodes = np.zeros((node_count, 3))
        for pos, i in verticesDict.items():
            self.nodes[i - 1, :] = pos
        return


def set_stats(
              grains: Sequence[float],
              ar: Optional[Sequence[float]] = None,
              omega: Optional[Sequence[float]] = None,
              deq_min: Optional[float] = None,
              deq_max: Optional[float] = None,
              asp_min: Optional[float] = None,
              asp_max: Optional[float] = None,
              omega_min: Optional[float] = None,
              omega_max: Optional[float] = None,
              size: int = 100,
              voxels: int = 60,
              gtype: str = 'Elongated',
              rveunit: str = 'um',
              periodicity: Union[bool, str] = False,
              VF: Optional[float] = None,
              phasename: Optional[str] = None,
              phasenum: Optional[int] = None,
              save_file: bool = False) -> dict[str, Any]:
    """
    Create a dictionary containing statistical grain and RVE information

    Parameters
    ----------
    grains : list of float
        Parameters [sigma, loc, scale] of lognormal distribution for equivalent diameter
    ar : list of float, optional
        Parameters [sigma, loc, scale] of lognormal distribution for aspect ratio (required for Elongated grains)
    omega : list of float, optional
        Parameters [kappa, loc] of von Mises distribution for tilt angle (required for Elongated grains)
    deq_min, deq_max : float, optional
        Minimum and maximum cutoff for equivalent diameter
    asp_min, asp_max : float, optional
        Minimum and maximum cutoff for aspect ratio
    omega_min, omega_max : float, optional
        Minimum and maximum cutoff for tilt angle
    size : int, optional
        Side length of cubic RVE
    voxels : int, optional
        Number of voxels per side of RVE
    gtype : str, optional
        Grain type, either 'Elongated' or 'Equiaxed'
    rveunit : str, optional
        Output length units ('µm', 'um', 'mm', or 'm'); RVE dimensions are in micrometers
    periodicity : bool or str, optional
        Whether RVE is periodic
    VF : float, optional
        Volume fraction of phase
    phasename : str, optional
        Name of phase
    phasenum : int, optional
        Phase number
    save_file : bool, optional
        If True, save the dictionary as JSON

    Returns
    -------
    ms_stats : dict
        Dictionary containing statistical grain data, RVE info, simulation settings, and phase info

    Notes
    -----
    - Checks consistency of grain type and required parameters
    - Sets default cutoff values if not provided
    - Supports saving statistical info to JSON
    """

    rveunit = normalize_length_unit(rveunit)

    # type of grains either 'Elongated' or 'Equiaxed'
    if not (gtype == 'Elongated' or gtype == 'Equiaxed'):
        raise ValueError('Wrong grain type given in set_stats: {}'
                         .format(gtype))
    if gtype == 'Elongated' and (ar is None or omega is None):
        raise ValueError('If elliptical grains are specified, aspect ratio ' +
                         '(ar) and orientation (omega) need to be given.')
    if gtype == 'Equiaxed' and (ar is not None or omega is not None):
        logging.warning('Equiaxed grains have been specified, but aspect ratio' +
                        ' (ar) and orientation (omega) have been provided. ' +
                        'Will change grain type to "Elongated".')
        gtype = 'Elongated'

    # define cutoff values
    # cutoff deq
    if deq_min is None:
        deq_min = 1.3 * grains[1]  # 316L: 8
    if deq_max is None:
        deq_max = grains[1] + grains[2] + 6. * grains[0]  # 316L: 30
    if gtype == 'Elongated':
        # cutoff asp
        if asp_min is None:
            asp_min = np.maximum(1., ar[1])  # 316L: 1
        if asp_max is None:
            asp_max = ar[2] + ar[0]  # 316L: 3
        # cutoff omega
        if omega_min is None:
            omega_min = -np.pi  # omega[1] - 2 * omega[0]
        if omega_max is None:
            omega_max = np.pi  # omega[1] + 2 * omega[0]

    # RVE box size
    lx = ly = lz = size  # size of box in each direction
    # number of voxels
    nx = ny = nz = voxels  # number of voxels in each direction
    # specify RVE info
    if type(periodicity) is bool:
        pbc = periodicity
    else:
        pbc = True if periodicity == 'True' else False

    # check grain type
    # create the corresponding dict with statistical grain geometry information
    sig, loc, scale, kappa = stat_names(legacy=False)
    ms_stats = {'Grain type': gtype,
                'Equivalent diameter':
                    {sig: grains[0], loc: grains[1], scale: grains[2],
                     'cutoff_min': deq_min, 'cutoff_max': deq_max},
                'RVE':
                    {'sideX': lx, 'sideY': ly, 'sideZ': lz,
                     'Nx': nx, 'Ny': ny, 'Nz': nz},
                'Simulation': {'periodicity': pbc,
                               'output_units': rveunit},
                'Phase': {'Name': phasename,
                          'Number': phasenum,
                          'Volume fraction': VF}}
    if gtype == 'Elongated':
        ms_stats['Aspect ratio'] = {sig: ar[0], loc: ar[1], scale: ar[2],
                                    'cutoff_min': asp_min, 'cutoff_max': asp_max}
        ms_stats['Tilt angle'] = {kappa: omega[0], loc: omega[1],
                                  'cutoff_min': omega_min, 'cutoff_max': omega_max}
    if save_file:
        cwd = os.getcwd()
        json_dir = cwd + '/json_files'  # Folder to store the json files
        if not os.path.exists(json_dir):
            os.makedirs(json_dir)
        with open(json_dir + '/stat_info.json', 'w') as outfile:
            json.dump(ms_stats, outfile, indent=2)

    return ms_stats


class NodeSets(object):
    """
    Identify nodes on faces of a cuboidal mesh and store them in face-specific sets

    Parameters
    ----------
    nodes : ndarray
        Array of nodal coordinates of shape (n_nodes, 3)

    Attributes
    ----------
    F0yz, F0yz_full : list of int
        Nodes on left face
    F1yz, F1yz_full : list of int
        Nodes on right face
    Fx0z, Fx0z_full : list of int
        Nodes on bottom face
    Fx1z, Fx1z_full : list of int
        Nodes on top face
    Fxy0, Fxy0_full : list of int
        Nodes on rear face
    Fxy1, Fxy1_full : list of int
        Nodes on front face
    surfSet : list of int
        All nodes on any face

    Notes
    -----
    - Uses np.isclose to identify nodes lying on the boundaries
    - Each *_full list keeps a copy of the original face node indices
    - surfSet includes all nodes belonging to any face
    """
    def __init__(self, nodes):
        """Identify face, edge and corner nodes of a rectangular mesh.

        Parameters
        ----------
        nodes : ndarray
            Mesh node coordinates ordered by node number.

        Returns
        -------
        None
            Builds and stores face, edge and corner node sets on the boundary object.
        """
        self.F0yz = []  # left nodes
        self.F0yz_full = [] # left nodes copy

        self.F1yz = []  # right nodes
        self.F1yz_full = [] # right nodes copy

        self.Fx0z = []  # bottom nodes
        self.Fx0z_full = [] # bottom nodes copy

        self.Fx1z = []  # top nodes
        self.Fx1z_full = [] # top nodes copy

        self.Fxy0 = []  # rear nodes
        self.Fxy0_full = [] # rear nodes copy

        self.Fxy1 = []  # front nodes
        self.Fxy1_full = [] # front nodes copy

        self.surfSet = []  # nodes on any surface
        maxX = max(nodes[:, 0])
        minX = min(nodes[:, 0])
        maxY = max(nodes[:, 1])
        minY = min(nodes[:, 1])
        maxZ = max(nodes[:, 2])
        minZ = min(nodes[:, 2])
        # select all nodes on a surface and assign to face
        for i, coord in enumerate(nodes):
            surface = False
            if np.isclose(coord[0], maxX):
                surface = True
                self.F1yz.append(i)    # rightSet, nodes belong to the right face
                self.F1yz_full.append(i)
            if np.isclose(coord[0], minX):
                surface = True
                self.F0yz.append(i)    # leftSet, nodes belong to the left face
                self.F0yz_full.append(i)
            if np.isclose(coord[1], maxY):
                surface = True
                self.Fx1z.append(i)    # topSet, nodes belong to the top face
                self.Fx1z_full.append(i)
            if np.isclose(coord[1], minY):
                surface = True
                self.Fx0z.append(i)    # bottomSet, nodes belong to the bottom face
                self.Fx0z_full.append(i)
            if np.isclose(coord[2], maxZ):
                surface = True
                self.Fxy1.append(i)    # frontSet, nodes belong to the front face
                self.Fxy1_full.append(i)
            if np.isclose(coord[2], minZ):
                surface = True
                self.Fxy0.append(i)    # rearSet, nodes belong to the rear face
                self.Fxy0_full.append(i)
            if surface:
                self.surfSet.append(i) # set for all nodes that belong to the faces (includes all previous face sets)

        #########
        # EDGES #
        #########
        # top front edge
        E_T1 = np.intersect1d(self.Fxy1, self.Fx1z)
        self.Ex11_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_T1)
        self.Ex11 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_T1)
        # top back edge
        E_T3 = np.intersect1d(self.Fxy0, self.Fx1z)
        self.Ex10_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_T3)
        self.Ex10 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_T3)
        # top left edge
        E_T4 = np.intersect1d(self.F0yz, self.Fx1z)
        self.E01z_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_T4)
        self.E01z = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_T4)
        # top right edge
        E_T2 = np.intersect1d(self.F1yz, self.Fx1z)
        self.E11z_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_T2)
        self.E11z = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_T2)

        # bottom front edge
        E_B1 = np.intersect1d(self.Fxy1, self.Fx0z)
        self.Ex01_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_B1)
        self.Ex01 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_B1)
        # bottom rear edge
        E_B3 = np.intersect1d(self.Fxy0, self.Fx0z)
        self.Ex00_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_B3)
        self.Ex00 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 0], E_B3)
        # bottom left edge
        E_B4 = np.intersect1d(self.F0yz, self.Fx0z)
        self.E00z_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_B4)
        self.E00z = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_B4)
        # bottom right edge
        E_B2 = np.intersect1d(self.F1yz, self.Fx0z)
        self.E10z_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_B2)
        self.E10z = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 2], E_B2)

        # left front edge
        E_M1 = np.intersect1d(self.F0yz, self.Fxy1)
        self.E0y1_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M1)
        self.E0y1 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M1)
        # right front edge
        E_M2 = np.intersect1d(self.Fxy1, self.F1yz)
        self.E1y1_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M2)
        self.E1y1 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M2)
        # left rear edge
        E_M4 = np.intersect1d(self.Fxy0, self.F0yz)
        self.E0y0_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M4)
        self.E0y0 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M4)
        # right rear edge
        E_M3 = np.intersect1d(self.Fxy0, self.F1yz)
        self.E1y0_full = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M3)
        self.E1y0 = self.CreatePeriodicEdgeSets(self.surfSet, nodes[self.surfSet, 1], E_M3)

        ############
        # VERTICES #
        ############
        self.V001 = np.intersect1d(self.Ex01, self.E00z)[0]  # V1
        self.V101 = np.intersect1d(self.Ex01, self.E10z)[0]  # V2
        self.V000 = np.intersect1d(self.Ex00, self.E00z)[0]  # H1
        self.V100 = np.intersect1d(self.E10z, self.Ex00)[0]  # H2
        self.V111 = np.intersect1d(self.Ex11, self.E11z)[0]  # V3
        self.V110 = np.intersect1d(self.E11z, self.Ex10)[0]  # H3
        self.V011 = np.intersect1d(self.Ex11, self.E01z)[0]  # V4
        self.V010 = np.intersect1d(self.Ex10, self.E01z)[0]  # H4

        CORNERNODES = [self.V000, self.V100, self.V010, self.V001, self.V011, self.V101, self.V110, self.V111]

        #####################
        # CreateEdgeNodeset #
        #####################
        EdgeNodes = []
        EdgeNodes.extend(self.Ex11)
        EdgeNodes.extend(self.Ex10)
        EdgeNodes.extend(self.E01z)
        EdgeNodes.extend(self.E11z)
        EdgeNodes.extend(self.Ex01)
        EdgeNodes.extend(self.Ex00)
        EdgeNodes.extend(self.E00z)
        EdgeNodes.extend(self.E10z)
        EdgeNodes.extend(self.E0y1)
        EdgeNodes.extend(self.E1y1)
        EdgeNodes.extend(self.E0y0)
        EdgeNodes.extend(self.E1y0)

        # Remove Corner Nodes from Edge Nodesets
        self.Ex11P = self.RemoveItemInList(self.Ex11_full, CORNERNODES) # top front edge
        self.Ex10P = self.RemoveItemInList(self.Ex10_full, CORNERNODES) # top rear edge
        self.Ex01P = self.RemoveItemInList(self.Ex01_full, CORNERNODES) # bottom front edge
        self.Ex00P = self.RemoveItemInList(self.Ex00_full, CORNERNODES) # bottom rear edge
        self.E01zP = self.RemoveItemInList(self.E01z_full, CORNERNODES) # top left edge
        self.E00zP = self.RemoveItemInList(self.E00z_full, CORNERNODES) # bottom left edge
        self.E10zP = self.RemoveItemInList(self.E10z_full, CORNERNODES) # bottom right edge
        self.E11zP = self.RemoveItemInList(self.E11z_full, CORNERNODES) # top right edge
        self.E0y0P = self.RemoveItemInList(self.E0y0_full, CORNERNODES) # left rear edge
        self.E1y0P = self.RemoveItemInList(self.E1y0_full, CORNERNODES) # right rear edge
        self.E1y1P = self.RemoveItemInList(self.E1y1_full, CORNERNODES) # right front edge
        self.E0y1P = self.RemoveItemInList(self.E0y1_full, CORNERNODES) # left front edge

        ######### Sorts the Nodesets with respect to their coordinates
        # print('Pure surface nodes after deleting edge and corner nodes')

        # Pure BottomSet nodes without vertices and edges.
        self.Fx0zP = self.RemoveItemInList(self.Fx0z_full, CORNERNODES)
        self.Fx0zP = self.RemoveItemInList(self.Fx0zP, EdgeNodes)
        # print("Bottom Face: ", len(self.Fx0zP))

        # Pure TopSet nodes without vertices and edges.
        self.Fx1zP = self.RemoveItemInList(self.Fx1z_full, CORNERNODES)
        self.Fx1zP = self.RemoveItemInList(self.Fx1zP, EdgeNodes)
        # print("Top Face: ", len(self.Fx1zP))

        # Pure LeftSet nodes without vertices and edges.
        self.F0yzP = self.RemoveItemInList(self.F0yz_full, CORNERNODES)
        self.F0yzP = self.RemoveItemInList(self.F0yzP, self.Fx1zP)
        self.F0yzP = self.RemoveItemInList(self.F0yzP, self.Fx0zP)
        self.F0yzP = self.RemoveItemInList(self.F0yzP, EdgeNodes)
        # print("Left Face: ", len(self.F0yzP))

        # Pure RightSet nodes without vertices and edges.
        self.F1yzP = self.RemoveItemInList(self.F1yz_full, CORNERNODES)
        self.F1yzP = self.RemoveItemInList(self.F1yzP, self.Fx1zP)
        self.F1yzP = self.RemoveItemInList(self.F1yzP, self.Fx0zP)
        self.F1yzP = self.RemoveItemInList(self.F1yzP, EdgeNodes)
        # print("Right Face: ", len(self.F1yzP))

        # Pure FrontSet nodes without vertices and edges.
        self.Fxy1P = self.RemoveItemInList(self.Fxy1_full, CORNERNODES)
        self.Fxy1P = self.RemoveItemInList(self.Fxy1P, self.Fx1zP)
        self.Fxy1P = self.RemoveItemInList(self.Fxy1P, self.Fx0zP)
        self.Fxy1P = self.RemoveItemInList(self.Fxy1P, self.F0yzP)
        self.Fxy1P = self.RemoveItemInList(self.Fxy1P, self.F1yzP)
        self.Fxy1P = self.RemoveItemInList(self.Fxy1P, EdgeNodes)
        # print("Front Face: ", len(self.Fxy1P))

        # Pure RearSet nodes without vertices and edges.
        self.Fxy0P = self.RemoveItemInList(self.Fxy0_full, CORNERNODES)
        self.Fxy0P = self.RemoveItemInList(self.Fxy0P, self.Fx1zP)
        self.Fxy0P = self.RemoveItemInList(self.Fxy0P, self.Fx0zP)
        self.Fxy0P = self.RemoveItemInList(self.Fxy0P, self.F0yzP)
        self.Fxy0P = self.RemoveItemInList(self.Fxy0P, self.F1yzP)
        self.Fxy0P = self.RemoveItemInList(self.Fxy0P, EdgeNodes)
        # print("Rear Face: ", len(self.Fxy0P))

        # Order opposite surfaces in the same way so that corresponding nodes are directly at same position in nodeSet
        self.Fx0zP = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 0],
                                                               nodes[self.surfSet, 2], self.Fx0zP) # BottomSet

        self.Fx1zP = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 0],
                                                               nodes[self.surfSet, 2], self.Fx1zP) # TopSet

        self.F0yzP = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 1],
                                                               nodes[self.surfSet, 2], self.F0yzP) # LeftSet

        self.F1yzP = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 1],
                                                               nodes[self.surfSet, 2], self.F1yzP)  # RightSet

        self.Fxy1P = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 0],
                                                               nodes[self.surfSet, 1], self.Fxy1P)  # FrontSet

        self.Fxy0P = self.CreatePeriodicNodeSets(self.surfSet, nodes[self.surfSet, 0],
                                                               nodes[self.surfSet, 1], self.Fxy0P)  # RearSet


    def CreatePeriodicNodeSets(self, Nodes, sortCoord1, sortCoord2, NodeSet):
        """
        Create a sorted list of nodes for a surface to facilitate periodic boundary conditions

        Parameters
        ----------
        Nodes : list of int
            List of all node indices in the mesh
        sortCoord1 : list or ndarray
            Coordinates of nodes along the first sorting direction
        sortCoord2 : list or ndarray
            Coordinates of nodes along the second sorting direction
        NodeSet : list of int
            Node indices on a surface to be sorted

        Returns
        -------
        sortedList : list of int
            Node indices sorted according to sortCoord1 and sortCoord2
        """
        import operator
        startList = []
        sortedList = []
        for number in NodeSet:
            startList.append([number, sortCoord1[Nodes.index(number)], sortCoord2[Nodes.index(number)]])
        startList.sort(key=operator.itemgetter(1, 2))
        for item in range(len(startList)):
            sortedList.append(startList[item][0])

        return sortedList


    def CreatePeriodicEdgeSets(self, Nodes, sortCoord, NodeSet):
        """
        Create a sorted list of nodes along an edge to facilitate periodic boundary conditions

        Parameters
        ----------
        Nodes : list of int
            List of all node indices in the mesh
        sortCoord : list or ndarray
            Coordinates of nodes along the sorting direction
        NodeSet : list of int
            Node indices on the edge to be sorted

        Returns
        -------
        sortedList : list of int
            Node indices sorted according to sortCoord
        """
        import operator
        startList = []
        sortedList = []
        for number in NodeSet:
            startList.append([number, sortCoord[Nodes.index(number)]])
        startList.sort(key=operator.itemgetter(1))
        for item in range(len(startList)):
            sortedList.append(startList[item][0])

        return sortedList

    def RemoveItemInList(self, NodeList, ReplaceNodeList):
        """
        Remove a set of nodes from a list of nodes

        Parameters
        ----------
        NodeList : list of int
            Original list of node indices
        ReplaceNodeList : list of int
            Node indices to be removed from NodeList

        Returns
        -------
        NodeList : list of int
            Updated list after removing the specified nodes

        Notes
        -----
        Removes the selected entries from ``NodeList`` in place.
        """
        for item in ReplaceNodeList:
            try:
                NodeList.remove(item)
            except ValueError:
                pass

        return NodeList

