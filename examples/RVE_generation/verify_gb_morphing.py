"""Audit a Kanapy GB replay with NumPy and SciPy, independent of the optimizer.

Requires Kanapy version 7.0.0 or higher

Execute with:
python examples/RVE_generation/verify_gb_morphing.py

With no replay argument, audit the 16-grain reference and its statistical
target in examples/fixtures. For a custom run, supply the NPZ written by
kanapy.tet.gb_morphing.save_replay and optionally its target JSON.

The tetrahedralization connects each grain shell to its saved interior anchor.
A failed star test rejects this construction. It does not imply that another
constrained tetrahedralizer would fail on the same surface.

Author: Alexander Hartmaier
ICAMS, Ruhr University Bochum, Germany
December 2026

Copyright (c) 2026 by the Author
This file is part of the kanapy package distributed under the
GNU AFFERO GENERAL PUBLIC LICENSE
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_nonincident(x, tri, tol):
    """Triangle separating-axis test with additional in-plane axes for coplanar pairs."""
    xyz = x[tri]
    lo, hi = xyz.min(1), xyz.max(1)
    pairs = cKDTree((hi + lo)/2).query_pairs((hi-lo).max()+tol, p=np.inf,
                                             output_type='ndarray')
    for start in range(0, len(pairs), 20000):
        a, b = pairs[start:start+20000].T
        use = ((lo[a] <= hi[b]+tol).all(1) & (lo[b] <= hi[a]+tol).all(1)
               & ~(tri[a, :, None] == tri[b, None, :]).any(axis=(1, 2)))
        if not use.any():
            continue
        u, v = xyz[a[use]], xyz[b[use]]
        e, f = np.roll(u, 1, 1)-u, np.roll(v, 1, 1)-v
        n = np.cross(e[:, 0], e[:, 1])[:, None]
        m = np.cross(f[:, 0], f[:, 1])[:, None]
        axes = np.concatenate((n, m, np.cross(n, e), np.cross(m, f),
                               np.cross(e[:, :, None], f[:, None]).reshape(-1, 9, 3)), axis=1)
        p, q = axes @ u.transpose(0, 2, 1), axes @ v.transpose(0, 2, 1)
        gap = np.maximum(p.min(2)-q.max(2), q.min(2)-p.max(2))
        require((gap > tol*np.linalg.norm(axes, axis=2)).any(1).all(),
                'nonincident triangle contact')


def tet_integrals(points, tets, owner, n):
    """Degree-two four-point quadrature about each tetrahedron's centroid."""
    x = points[tets]
    v = np.linalg.det(x[:, 1:] - x[:, :1])/6
    require(np.all(v > 1e-14*np.prod(np.ptp(points, axis=0))), 'inverted or tiny tet')
    q = x.mean(1, keepdims=True)
    samples = q + (x-q)/np.sqrt(5.)
    volumes = np.bincount(owner, weights=v, minlength=n)
    require(np.all(volumes > 0), 'empty grain')
    centroids = np.zeros((n, 3))
    np.add.at(centroids, owner, v[:, None]*q[:, 0])
    centroids /= volumes[:, None]
    d = samples-centroids[owner, None]
    cov = np.zeros((n, 3, 3))
    np.add.at(cov, owner, (d.transpose(0, 2, 1) @ d)*v[:, None, None]/4)
    return v, volumes, centroids, cov/volumes[:, None, None]


def tails(a):
    if len(a) == 0:
        return None
    return dict(zip(('min', 'p05', 'median', 'p95', 'max'),
                    np.percentile(a, [0, 5, 50, 95, 100]).tolist()))


def audit(x, tri, pairs, boundary, box, ids, anchors):
    """Return a quality report and a labeled conforming mesh for one saved state."""
    scale = max(box)
    tol = 1e-10*scale
    require(np.isfinite(x).all() and (x >= -tol).all() and (x <= box+tol).all(),
            'vertex outside box')
    require(np.all((tri >= 0) & (tri < len(x))), 'invalid node ID')
    require(len(np.unique(np.sort(tri, axis=1), axis=0)) == len(tri), 'duplicate facet')
    require(len(np.unique(ids)) == len(ids) and -1 not in ids, 'invalid IDs')
    internal = boundary == 0
    require(np.isin(pairs[:, 0], ids).all() and np.isin(pairs[internal, 1], ids).all()
            and (pairs[~internal, 1] == -1).all()
            and (pairs[:, 0] != pairs[:, 1]).all() and np.isin(boundary, range(7)).all(),
            'invalid grain pair')
    p = x[tri]
    e = np.roll(p, -1, 1) - p
    normal = np.cross(e[:, 0], e[:, 1])/2
    area = np.linalg.norm(normal, axis=1)
    require((area > 1e-13*scale**2).all(), 'degenerate triangle')
    for side in range(6):
        dim = side//2
        select = boundary == side+1
        require(np.all(abs(p[select, :, dim] - (side % 2)*box[dim]) <= tol)
                and np.all(normal[select, dim]*(2*(side % 2)-1) > 0)
                and np.isclose(area[select].sum(), np.prod(box)/box[dim], atol=0, rtol=1e-9),
                'invalid exterior coverage or winding')
    check_nonincident(x, tri, tol)
    # Opposite oriented copies of a GB appear in different grain shells.
    shells = np.vstack((tri, tri[internal, ::-1]))
    labels = np.r_[pairs[:, 0], pairs[internal, 1]]
    index = {g:i for i,g in enumerate(ids)}
    owner = np.array([index[g] for g in labels])
    edges = np.vstack([np.column_stack((owner, shells[:, k], shells[:, (k+1)%3]))
                       for k in range(3)])
    require(len(np.unique(edges, axis=0)) == len(edges) and
            np.array_equal(np.unique(edges, axis=0), np.unique(edges[:, [0, 2, 1]], axis=0)),
            'shell not closed and oriented')
    points = np.vstack((x, anchors))
    tets = np.column_stack((len(x)+owner, shells))
    # Each shell edge above gives two opposite cone facets within a grain.
    # The remaining facets are exactly the input triangles with their labels.
    v, volumes, centers, cov = tet_integrals(points, tets, owner, len(ids))
    require(np.isclose(v.sum(), np.prod(box), atol=0, rtol=1e-9), 'box volume mismatch')
    flux = np.sum(p.mean(1)*normal, axis=1)/3
    surface_volumes = np.bincount(owner, weights=np.r_[flux, -flux[internal]])
    require(np.allclose(surface_volumes, volumes, rtol=1e-9, atol=1e-13*scale**3),
            'surface and volume disagree')
    tet_edges = sum(np.sum((points[tets[:, i]]-points[tets[:, j]])**2, axis=1)
                    for i,j in combinations(range(4), 2))
    tq = 12*(3*v)**(2/3)/tet_edges
    h = (np.prod(box)/len(ids))**(1/3)
    incidence = defaultdict(set)
    edge_faces = defaultdict(list)
    face_area = defaultdict(float)
    normals = normal/area[:, None]
    for i, t in enumerate(tri):
        g1, g2 = pairs[i]
        key = tuple(sorted((g1, g2))) if internal[i] else (g1, -boundary[i])
        if internal[i]:
            face_area[key] += area[i]
            if g1 > g2:
                normals[i] *= -1
        for a,b in combinations(sorted(t), 2):
            edge_faces[a,b].append((i,key))
            incidence[a,b].add(g1)
            if internal[i]:
                incidence[a,b].add(g2)
    lengths, turns = [], []
    vertex_grains = defaultdict(set)
    for (a,b), grains in incidence.items():
        vertex_grains[a].update(grains)
        vertex_grains[b].update(grains)
        if len(grains) >= 3:
            lengths.append(np.linalg.norm(x[a]-x[b])/h)
        faces = edge_faces[a,b]
        if len(faces) == 2 and faces[0][1] == faces[1][1] and internal[faces[0][0]]:
            cosine = normals[faces[0][0]] @ normals[faces[1][0]]
            turns.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    angles = np.degrees(np.arctan2(2*area[:, None], -(e*np.roll(e, 1, 1)).sum(2))).min(1)
    quality = 4*np.sqrt(3)*area/(e*e).sum((1,2))
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, :, -1]
    tilt = np.arctan2(major[:, 1], major[:, 0]) % np.pi
    valid = ((values[:, 2]-values[:, 1] > 1e-8*values[:, 2])
             & (np.linalg.norm(major[:, :2], axis=1) > 1e-8))
    five = [i for i, grains in vertex_grains.items() if len(grains) >= 5]
    exterior = np.any((x[five] <= tol) | (x[five] >= box-tol), axis=1)
    report = dict(five_plus_boundary=int(exterior.sum()), five_plus_interior=int((~exterior).sum()),
                  grains=len(ids), tetrahedra=len(v), tet_quality=tails(tq),
                  tet_quality_below_01=int((tq < .1).sum()),
                  box_volume_error=float(abs(v.sum()/np.prod(box)-1)),
                  max_relative_volume_difference=float(abs(surface_volumes/volumes-1).max()),
                  gb_min_angle=tails(angles[internal]), exterior_min_angle=tails(angles[~internal]),
                  gb_quality=tails(quality[internal]), exterior_quality=tails(quality[~internal]),
                  junction_over_h=tails(lengths), within_gb_normal_turn_deg=tails(turns),
                  junctions=len(lengths), four_plus_vertices=sum(len(g)>=4 for g in vertex_grains.values()),
                  small_interfaces=int(sum(a < .02*h*h for a in face_area.values())),
                  diameter=tails((6*volumes/np.pi)**(1/3)),
                  aspect=tails(np.sqrt(values[:, 2]/values[:, 0])),
                  sorted_axial_deg=np.sort(np.degrees(tilt[valid])).tolist())
    return report, dict(points=points, tets=tets, labels=labels, volumes=volumes,
                        grain_ids=ids, centroids=centers, covariances=cov)


def compare_descriptors(tets, target, recorded):
    """Independent lognormal quantiles and axial CDF distances from tetra quadrature."""
    from scipy.stats import lognorm, vonmises

    lam, basis = np.linalg.eigh(tets['covariances'])
    d = (6*tets['volumes']/np.pi)**(1/3)
    r = np.sqrt(lam[:, 2]/lam[:, 0])
    p = (np.arange(len(d))+.5)/len(d)
    errors = {}
    for value, name, key, bound in ((d, 'size', 'gs_param', 'diameter_bounds'),
                                    (r, 'aspect', 'ar_param', 'aspect_bounds')):
        sigma, loc, scale = target[key]
        lower, upper = target[bound]
        if sigma:
            law = lognorm(sigma, loc, scale)
            a, b = law.cdf([lower, np.inf if upper is None else upper])
            ref = law.ppf(a+(b-a)*p)
        else:
            ref = loc+scale
        if name == 'aspect':
            aspect_ref = ref
        residual = np.log(np.sort(value)/ref)
        errors[name] = float(np.mean(residual**2)/2)
    x,y = basis[:, :2, 2].T
    k, phase = target['om_param']
    phi = (2*np.arctan2(y,x)-phase) % (2*np.pi)-np.pi
    smooth = lambda t: 3*np.minimum(t, 1)**2-2*np.minimum(t, 1)**3
    weights = smooth(1000*(1-lam[:, 1]/lam[:, 2]))*smooth(1e4*(x*x+y*y))
    law = vonmises(k)
    resultant = law.expect(np.cos, lb=-np.pi, ub=np.pi)
    delta = np.mean(weights*np.exp(1j*phi))-resultant
    errors['tilt'] = float(abs(delta)**2/2 + 2*(1-weights.mean()))
    if 'elongation' in recorded:
        # The second quantile fit uses the same aspect law, ranked by a/b.
        elongation = np.sqrt(lam[:, 2]/lam[:, 1])
        errors['elongation'] = float(.5*np.mean(np.log(np.sort(elongation)/aspect_ref)**2))
        errors['minor_axis'] = float(.125*np.mean(np.log(lam[:, 1]/lam[:, 0])**2))
        gap_weight = smooth(1000*(1-lam[:, 1]/lam[:, 2]))
        errors['out_of_plane'] = float(.5*np.mean(1-gap_weight*(1-basis[:, 2, 2]**2)))
    discrepancy = max(abs(errors[k]-recorded[k]) for k in errors)
    require(discrepancy < 1e-8, 'tet and surface descriptor losses disagree')
    f = law.cdf(np.sort(phi[weights == 1]))
    kuiper = None
    if len(f):
        gap = f-np.arange(len(f))/len(f)
        kuiper = float(np.ptp(gap)+1/len(f))
    return dict(losses=errors, max_discrepancy=discrepancy, kuiper=kuiper, valid=len(f))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path, nargs='?',
                        help='trajectory NPZ (default: examples/fixtures/gb_morphing_replay.npz)')
    parser.add_argument('--target', type=Path, help='cross-check first and last state loss terms')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--tets', type=Path, help='Save the final tetrahedral mesh as a compressed NPZ')
    args = parser.parse_args(argv)
    if args.replay is None:
        fixtures = Path(__file__).resolve().parents[1] / 'fixtures'
        args.replay = fixtures / 'gb_morphing_replay.npz'
        if args.target is None:
            args.target = fixtures / 'gb_morphing_target.json'
    states = []
    with np.load(args.replay, allow_pickle=False) as data:
        fixed = [data[k] for k in ('triangles', 'face_grains', 'boundary_ids', 'box', 'grain_ids', 'anchors')]
        trajectory = data['points']
        history = json.loads(str(data['history']))
        require(len(trajectory) == len(history), 'trajectory length')
        require(np.all(np.diff([h['energy'] for h in history]) < 0), 'nondecreasing objective')
        for i, x in enumerate(trajectory):
            try:
                report, mesh = audit(x, *fixed)
                if args.target and i in (0, len(history)-1):
                    target = json.loads(args.target.read_text())
                    report['independent_fit'] = compare_descriptors(mesh, target, history[i])
            except ValueError as exc:
                raise ValueError(f'State {i}: {exc}') from exc
            states.append(report)
    if args.tets:
        np.savez_compressed(args.tets, **mesh)
    summary = json.dumps(dict(sha256=hashlib.sha256(args.replay.read_bytes()).hexdigest(),
                              states=states), indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(summary+'\n')
    else:
        print(summary)


if __name__ == '__main__':
    main()
