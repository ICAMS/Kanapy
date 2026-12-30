"""Portable labelled VTK unstructured grids, with xyz-indexed hexahedra or tets."""
import numpy as np


def _hexahedra(rve):
    """Build a VTK hexahedron for each voxel.

    Parameters
    ----------
    rve : VoxelRVE
        Native grid to expand into hexahedra.

    Returns
    -------
    tuple
        Point coordinates, cell connectivity, grain IDs and VTK cell type.
    """
    shape = np.array(rve.labels.shape)
    nodes = np.moveaxis(np.indices(shape+1), 0, -1).reshape(-1, 3)
    points = rve.domain.origin + nodes*rve.domain.spacing(shape)
    offsets = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    base = np.indices(shape).reshape(3, -1)
    cells = np.ravel_multi_index(base, shape+1)[:, None] + np.ravel_multi_index(offsets.T, shape+1)
    return points, cells, rve.labels.ravel(), 12


def write_vtu(rve, path, *, orientations=None):
    """Export native cells. Point IDs in the periodic map are zero-based.

    Parameters
    ----------
    rve : RVE
        Native voxel or tetrahedral model.
    path : str or pathlib.Path
        Destination file path.
    orientations : OrientationAssignment, optional
        Grain orientations indexed by grain and phase ID.

    Returns
    -------
    Path
        Written VTU file.
    """
    table = rve.grain_table()
    if getattr(rve, 'tets', None) is not None:
        points, cells, labels, kind = rve.points, rve.tets, rve.grain_ids, 10
    else:
        points, cells, labels, kind = _hexahedra(rve)
    order = np.argsort(table.ids)
    rows = order[np.searchsorted(table.ids[order], labels)]
    assignment = rve.orientations if orientations is None else orientations
    angles = None if assignment is None else assignment.aligned(table)[rows]

    with path.open('w', encoding='ascii') as stream:
        def array(name, data, dtype=None, *, components=1):
            """Write a numeric data array to the open VTU document.

            Parameters
            ----------
            name : str
                VTK array name.
            data : array_like
                Numbers to serialize.
            dtype : str, optional
                VTK numeric type name.
            components : int, optional
                Values per VTK tuple, independent of the ASCII row width.

            Returns
            -------
            None
                Writes the array to the open VTK output stream.
            """
            data = np.asarray(data)
            floating = data.dtype.kind == 'f'
            dtype = dtype or ('Float64' if floating else 'Int64')
            stream.write(f'<DataArray type="{dtype}" Name="{name}" '
                         f'NumberOfComponents="{components}" format="ascii">\n')
            np.savetxt(stream, data, fmt='%.17g' if floating else '%d')
            stream.write('</DataArray>\n')

        stream.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" '
                     'version="0.1" byte_order="LittleEndian"><UnstructuredGrid>\n'
                     f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">\n'
                     '<Points>\n')
        array('Points', points, components=3)
        stream.write('</Points><Cells>\n')
        # Connectivity is a scalar stream. Offsets delimit the cells.
        array('connectivity', cells)
        array('offsets', np.arange(1, len(cells)+1)*cells.shape[1])
        array('types', np.full(len(cells), kind), 'UInt8')
        stream.write('</Cells>\n')
        if rve.domain.periodic and getattr(rve, 'master', None) is not None:
            stream.write('<PointData>\n')
            array('MasterNodeID', rve.master)
            array('ImageShift', rve.shifts, components=3)
            stream.write('</PointData>\n')
        stream.write('<CellData Scalars="GrainID">\n')
        array('GrainID', labels)
        array('PhaseID', table.phase_ids[rows])
        if angles is not None:
            array('BungeEuler_'+assignment.unit, angles, components=3)
        stream.write('</CellData></Piece></UnstructuredGrid></VTKFile>\n')
    return path
