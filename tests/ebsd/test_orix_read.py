"""Optional real-map smoke test, including parity with the legacy local graph."""
from pathlib import Path

import numpy as np
import pytest


def test_316l_graph_parity():
    pytest.importorskip('orix')
    from kanapy import ebsd
    from kanapy.texture import find_similar_regions_by_misorientation
    from orix.quaternion.symmetry import Oh

    path = Path(__file__).resolve().parents[2]/'examples/fixtures/ebsd_316L_500x500.ang'
    scan = ebsd.read(path)
    assert scan.phase_names == {0: 'Iron fcc'}
    np.testing.assert_allclose(scan.spacing, [2.961, 2.961])
    rec = ebsd.segment(scan, misorientation_deg=5, method="local")
    assert rec.labels.labels.shape == (169, 169)
    labels, n = find_similar_regions_by_misorientation(
        scan.orientations.quaternions[scan.source_indices], rec.labels.valid, Oh)
    assert n == 1372
    np.testing.assert_array_equal(rec.labels.labels, labels)


def test_clean_reconstruction_matches_file_workflow_and_plots(monkeypatch):
    pytest.importorskip('orix')
    import matplotlib.pyplot as plt
    import kanapy as kn
    from kanapy.ebsd.io import EBSDDataLoader

    path = Path(__file__).resolve().parents[2]/'examples/fixtures/ebsd_316L_500x500.ang'
    reference = kn.build_ebsd_graph(path)
    scan = kn.ebsd.read(path)
    monkeypatch.setattr(EBSDDataLoader, 'load', lambda *args: pytest.fail('Reread input'))
    rec = kn.ebsd.segment(scan)
    graph = rec.graph
    assert len(graph) == 122
    assert set(graph) == set(reference.full_graph)
    assert set(map(frozenset, graph.edges)) == set(map(frozenset, reference.full_graph.edges))
    np.testing.assert_array_equal(rec.labels.labels, reference.full_graph.graph['label_map'].T)
    np.testing.assert_array_equal(rec.source_indices, scan.source_indices)
    report = rec.measure()
    parent = report.image.parent_ids
    assert len(report.ids) == len(graph)
    assert report.degrees.max() == 17
    np.testing.assert_array_equal(report.degrees, [graph.degree(parent[i]) for i in report.ids])
    pairs = {frozenset(parent[i] for i in pair) for pair in report.contacts.pairs}
    assert pairs == set(map(frozenset, graph.edges))

    calls = []

    def show(*args, **kwargs):
        calls.append(len(plt.gcf().axes))
        plt.close('all')

    monkeypatch.setattr(plt, 'show', show)
    for plot, kwargs in [(rec.plot_histograms, dict(iphase=0)), (rec.plot_mo_map, {}),
                         (rec.plot_ipf_map, dict(iphase=0)), (rec.plot_segmentation, {}),
                         (rec.plot_pf, {}), (rec.plot_graph_overlay, {}),
                         (rec.plot_graph, {}), (rec.plot_ipf_key, {})]:
        calls.clear()
        plot(**kwargs)
        assert calls and all(calls), plot.__name__


def test_multiphase_reconstruction_preserves_xy_and_boundary_lengths(monkeypatch):
    pytest.importorskip('orix')
    from orix.crystal_map import CrystalMap, PhaseList
    from orix.quaternion import Orientation
    import kanapy as kn
    from kanapy.ebsd.io import EBSDDataLoader, LoadedEBSDData

    xy = np.indices((6, 12))
    phases = np.where(xy[1] < 6, 2, 7).ravel()
    crystal = CrystalMap(
        rotations=Orientation.from_euler(np.tile([.1, .2, .3], (72, 1))),
        phase_id=phases, x=2.*xy[1].ravel(), y=3.*xy[0].ravel(), scan_unit='um',
        phase_list=PhaseList(names=['left', 'right'], point_groups=['m-3m']*2, ids=[2, 7]))
    data = LoadedEBSDData(emap=crystal, sh_x=6, sh_y=12, dx=2., dy=3., npx=72)
    monkeypatch.setattr(EBSDDataLoader, 'load', lambda *args: data)
    scan = kn.ebsd.read('two.ang')
    config = kn.EBSDGraphConfig(min_grain_size_pixels=4)
    result = kn.ebsd.build_ebsd_graph(scan, config=config)
    rec = kn.ebsd.segment(scan, config=config, misorientation_deg=7)
    assert rec.graph_result.config.max_misorientation_degrees == 7
    assert config.max_misorientation_degrees == 5
    assert rec.graph.number_of_edges() == result.full_graph.number_of_edges() == 1
    assert rec.labels.labels.shape == (12, 6)
    np.testing.assert_array_equal(rec.labels.phase_ids, phases.reshape(6, 12).T)
    report = rec.measure()
    np.testing.assert_allclose(report.contacts.measures, [18.])
    np.testing.assert_allclose(report.measures, [216., 216.])
