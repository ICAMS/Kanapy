"""Measure the 316L map and compare two native periodic RVEs on common sections.

Compares voxel-based and tet-based microstructure generation.
Requires Kanapy version 7.0.0 or higher.

Run from the checkout with PYTHONPATH=src. Output is written only if --output
is supplied. Repeated sampling tiles a small RVE and is not independent data.

Author: Alexander Hartmaier
ICAMS, Ruhr University Bochum, Germany
December 2026

Copyright (c) 2026 by the Author
This file is part of the kanapy package distributed under the
GNU AFFERO GENERAL PUBLIC LICENSE
"""
import argparse
from pathlib import Path

import numpy as np
import kanapy as kn


def run(output=None):
    source = Path(__file__).resolve().parents[1]/'fixtures/ebsd_316L_500x500.ang'
    scan = kn.ebsd.read(source)
    reconstruction = kn.ebsd.segment(scan, misorientation_deg=5)
    plan = kn.analysis.Plan2D.from_map(
        reconstruction.labels, min_pixels=10, two_point=('same_grain', 'phase'),
        lags=[(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)])
    observed = reconstruction.measure(plan=plan)
    target = kn.analysis.infer_3d(observed, diameter_bounds=(8., 19.), aspect_bounds=(1., 3.5))
    odf = kn.texture.fit(scan.orientations)
    domain = kn.Domain.cube(50., periodic=True)
    print(f'Measured {len(observed.ids)} profiles, selected {observed.selected.sum()}')
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    for method, options in [('voxel', kn.voxel.Options(shape=(30, 30, 30))),
                            ('tet', kn.tet.Options(max_steps=60, size_variance=.0016))]:
        model = kn.generate(target, domain=domain, method=method, options=options, seed=101)
        table = model.grain_table()
        reduced = kn.texture.reduce(odf, grains=table, seed=101)
        assigned = kn.texture.assign(reduced, grains=table, seed=101)
        native = kn.analysis.measure(model)
        sections = kn.analysis.sections(model, plan=plan, offsets_um=[7., 23., 39.], tile=True)
        comparison = kn.analysis.compare(observed, sections, plan=plan)
        print(method, len(table.ids), 'grains, volume', native.measures.sum(),
              'mean contacts', np.mean(native.degrees),
              'log diameter W1', comparison['log_diameter_w1'],
              'same-grain RMSE', comparison['two_point_rmse']['same_grain'])
        if output is not None:
            kn.export(model, output/f'{method}.vtu', orientations=assigned)
            fig, _ = kn.plot(model, cutaway=True)
            fig.savefig(output/f'{method}.png', dpi=140)
            fig, _ = kn.analysis.plot_comparison(observed, sections)
            fig.savefig(output/f'{method}_distributions.png', dpi=140)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    run(parser.parse_args().output)
