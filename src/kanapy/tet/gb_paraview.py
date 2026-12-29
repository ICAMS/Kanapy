"""Portable ASCII VTK XML output for ParaView, using NumPy only."""
from itertools import combinations
from pathlib import Path

import numpy as np

from .gb_morphing import star_tets
from .grain_moments import grain_moments


def write_vtu(mesh, path, *, anchors=None, surface=False):
    """Export a morphed partition as an unstructured grid.

    Pass result.anchors for volume output. Use ParaView's Slice filter on
    that grid to inspect interior grain IDs. With surface=True, export every
    interface once, including exterior triangles. Threshold BoundaryID at
    zero to hide the exterior. GrainID and NeighborID follow face winding.
    Exterior NeighborID repeats GrainID. Coordinates retain the input units.
    Periodic output includes both translated skin partners (DisplaySkin),
    zero-based MasterNodeID and the integer ImageShift from that node.

    Parameters
    ----------
    mesh : VoronoiSurfaceMesh
        Triangulated grain boundaries and junction topology.
    path : str or pathlib.Path
        Destination file path.
    anchors : ndarray, optional
        Interior star points in grain order.
    surface : bool, optional
        Export boundary triangles instead of volume tetrahedra.

    Returns
    -------
    Path
        Written ParaView unstructured grid.
    """
    path = Path(path)
    if path.suffix.lower() != '.vtu':
        raise ValueError('Specify a .vtu output file')
    s = mesh.surface
    images = getattr(mesh, 'periodic', None)
    if surface and images is not None:
        from .gb_periodic import display_faces
        cells, pairs, sources, skin = display_faces(mesh)
        points, kind = s.points, 5
        labels = pairs[:, 0]
        a, b, c = points[cells].transpose(1, 0, 2)
        fields = dict(NeighborID=pairs[:, 1], InterfaceID=sources,
                      DisplaySkin=skin.astype(int), BoundaryID=np.zeros(len(cells), int),
                      Area=.5*np.linalg.norm(np.cross(b-a, c-a), axis=1))
    elif surface:
        points, cells, kind = s.points, s.triangles, 5
        labels = np.array([a for a, _ in s.face_grains])
        fields = dict(NeighborID=np.array([a if b is None else b for a,b in s.face_grains]),
                      BoundaryID=s.boundary_ids, Area=s.areas)
    else:
        points, cells, labels = star_tets(mesh, anchors)
        kind = 10
        m = grain_moments(mesh)
        idx = np.searchsorted(m.ids, labels)
        outer = [a for a,b in s.face_grains if b is None]
        xyz = points[cells]
        volume = np.linalg.det(xyz[:,1:]-xyz[:,:1])/6
        edges = sum(((xyz[:,a]-xyz[:,b])**2).sum(axis=1) for a,b in combinations(range(4),2))
        fields = dict(BoundaryGrain=np.isin(labels, outer).astype(int),
                      EquivalentDiameter=np.cbrt(6*m.volumes[idx]/np.pi),
                      TetQuality=12*(3*volume)**(2/3)/edges)
    with path.open('w', encoding='ascii') as stream:
        def array(name, values, components=1, dtype=None):
            """Append a data array to the current VTU section.

            Parameters
            ----------
            name : str
                VTK array name.
            values : array_like
                Numeric values to serialize.
            components : int, optional
                Number of components in each tuple.
            dtype : str, optional
                VTK numeric type name.

            Returns
            -------
            None
                Writes the array to the open VTK output stream.
            """
            data = np.asarray(values)
            floating = data.dtype.kind == 'f'
            dtype = dtype or ('Float64' if floating else 'Int64')
            stream.write(f'<DataArray type="{dtype}" Name="{name}" '
                         f'NumberOfComponents="{components}" format="ascii">\n')
            np.savetxt(stream, data, fmt='%.17g' if floating else '%d')
            stream.write('</DataArray>\n')

        stream.write('<?xml version="1.0"?>\n'
                     '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
                     '<UnstructuredGrid>\n'
                     f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">\n'
                     '<Points>\n')
        array('Points', points, 3)
        stream.write('</Points>\n<Cells>\n')
        array('connectivity', cells)
        array('offsets', np.arange(1, len(cells)+1)*cells.shape[1])
        array('types', np.full(len(cells), kind), dtype='UInt8')
        stream.write('</Cells>\n')
        if images is not None:
            n = len(images.master)
            stream.write('<PointData>\n')
            array('MasterNodeID', np.r_[images.master, np.arange(n, len(points))])
            array('ImageShift', np.vstack((images.shifts, np.zeros((len(points)-n, 3), int))), 3)
            stream.write('</PointData>\n')
        stream.write('<CellData Scalars="GrainID">\n')
        array('GrainID', labels)
        for key, values in fields.items():
            array(key, values)
        stream.write('</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
    return path
