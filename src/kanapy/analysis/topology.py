"""Planar grain contacts measured on the cleaned rectangular EBSD label grid."""
from collections import Counter

import numpy as np


def grain_neighborhoods(labels, dx=1., dy=1.):
    """Measure edge-sharing neighbours and local GB junction candidates.

    Positive integers identify grains, zero denotes masked pixels. dx is the
    row spacing and dy the column spacing in Kanapy's geometry convention.
    A grain is censored if it reaches the frame or shares a side with a mask.
    Interior statistics restrict the focal grains only. The neighbours of
    these grains may themselves be censored.

    Each fully indexed 2x2 window represents one pixel corner. Three transitions
    around its perimeter identify a triple point. Four different labels identify
    a possible quadruple point. Four transitions with just two or three labels
    are ambiguous diagonal contacts and excluded from the junction denominator.
    Locations are (row, column) in pixel-centre coordinates, offset by 0.5.
    The raster cannot resolve five-way intersections or distinguish a four-way
    intersection from two sufficiently close triple points.

    Parameters
    ----------
    labels : ndarray
        Two-dimensional grain labels with zero for invalid pixels.
    dx : float, optional
        Physical spacing along the first array axis.
    dy : float, optional
        Physical spacing along the second array axis.

    Returns
    -------
    dict
        Grain areas, contact lengths, degrees, censored IDs and junction statistics.
    """
    a = np.asarray(labels)
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'iu' or np.any(a < 0):
        raise ValueError('Expected a nonempty 2D array of nonnegative grain IDs')
    if not np.isfinite([dx, dy]).all() or min(dx, dy) <= 0:
        raise ValueError('Pixel spacings must be finite and positive')
    ids, counts = np.unique(a[a > 0], return_counts=True)
    neighbors = {int(g): [] for g in ids}
    area = {int(g): float(n*dx*dy) for g, n in zip(ids, counts)}
    border = set(map(int, np.r_[a[0], a[-1], a[:, 0], a[:, -1]]))
    lengths = Counter()
    for left, right, length in ((a[:-1], a[1:], dy), (a[:, :-1], a[:, 1:], dx)):
        different = left != right
        pairs = np.sort(np.column_stack((left[different], right[different])), axis=1)
        for (u, v), count in zip(*np.unique(pairs, axis=0, return_counts=True)):
            if u == 0:
                border.add(int(v))
            else:
                lengths[int(u), int(v)] += float(count*length)
    for u, v in sorted(lengths):
        neighbors[u].append(v)
        neighbors[v].append(u)
    degree = {g: len(adjacent) for g, adjacent in neighbors.items()}

    def summary(grains):
        """Summarize the neighbour counts for a grain subset.

        Parameters
        ----------
        grains : iterable
            Grain IDs included in this population.

        Returns
        -------
        dict
            Counts and degree distribution of the selected grains.
        """
        d = np.array([degree[g] for g in grains])
        sizes = np.array([area[g] for g in grains])
        return dict(count=len(grains), histogram=dict(sorted(Counter(d.tolist()).items())),
                    mean=float(d.mean()) if d.size else None,
                    std=float(d.std()) if d.size else None,
                    area_degree_correlation=float(np.corrcoef(sizes, d)[0, 1])
                    if d.size and np.ptp(d) and np.ptp(sizes) else None)

    ring = np.stack((a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]), axis=-1)
    valid = (ring > 0).all(axis=-1)
    crossings = (ring != np.roll(ring, 1, axis=-1)).sum(axis=-1)
    triple = valid & (crossings == 3)
    four = valid & (crossings == 4)
    quad = four & (ring[..., 0] != ring[..., 2]) & (ring[..., 1] != ring[..., 3])
    ambiguous = four & ~quad
    junctions = []
    for i, j in np.argwhere(triple | quad):
        grains = sorted(set(map(int, ring[i, j])))
        junctions.append(dict(row=float(i+.5), column=float(j+.5), grains=grains,
                              order=len(grains)))
    n3, n4 = int(triple.sum()), int(quad.sum())
    return dict(neighbors=neighbors, degree=degree, area=area,
                contact_length=dict(lengths), censored=sorted(border.intersection(neighbors)),
                all_grains=summary(neighbors), interior=summary(neighbors.keys()-border),
                junctions=junctions, junction_counts={3: n3, 4: n4},
                higher_order_fraction=n4/(n3+n4) if n3+n4 else None,
                ambiguous_corners=int(ambiguous.sum()), masked_corners=int((~valid).sum()))
