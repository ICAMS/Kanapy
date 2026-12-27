"""Public behaviour frozen against Kanapy 6.5.5 plus local pre-migration sources."""
import inspect
import subprocess
import sys

from click.testing import CliRunner


def test_v6_imports_and_configuration():
    import kanapy as kn
    from kanapy.core.api import Microstructure
    from kanapy.core.cli import main
    from kanapy.texture import EBSDmap, ODF

    assert kn.Microstructure is Microstructure
    assert kn.EBSDmap is EBSDmap
    assert kn.ODF is ODF
    names = """
        EBSDGraphConfig EBSDGraphOutputOptions EBSDGraphResult EBSDmap Microstructure
        ODF build_ebsd_graph createOriset createOrisetRandom get_ipf_colors import_stats
        import_voxels load_ebsd_graph load_graph_result pickle2microstructure
        plot_mean_ellipsoids_from_stats plot_pole_figure plot_pole_figure_proj
        plot_polygons_3D plot_voxels_3D set_stats start write_graph_result_outputs write_stats
    """.split()
    assert set(names) <= set(kn.__all__)
    for name in names:
        assert callable(getattr(kn, name)), name
    m = Microstructure('from_voxels')
    attributes = """
        from_voxels geometry ialloy mesh name ngrains nparticles nphases particles
        precipit rve rve_stats rve_stats_labels simbox vf_vox
    """.split()
    assert all(hasattr(m, name) for name in attributes)
    assert m.from_voxels and m.nphases is None
    result = CliRunner().invoke(main, ['--help'])
    assert result.exit_code == 0
    for name in ('copyExamples', 'gui', 'readDocs', 'runTests', 'setupMTEX'):
        assert name in result.output


def test_existing_calls_and_defaults():
    import kanapy as kn
    m = kn.Microstructure('from_voxels')
    # Bind rather than execute costly workflows. Preserve positional slots.
    for func, args, expected in (
        (kn.Microstructure, ('from_voxels',), dict(name='Microstructure')),
        (kn.EBSDmap, ('file.ang', 8., .02), dict(gs_min=8., vf_min=.02, max_angle=5.,
                                                 connectivity=4, show_plot=True)),
        (m.init_RVE, (), dict(nsteps=1000)),
        (m.pack, (None, .1, .2), dict(k_rep=.1, k_att=.2, save_files=False,
                                    relaxation_steps=500)),
        (m.voxelize, (None, (2, 4, 8)), dict(dim=(2, 4, 8), method='apd')),
        (m.generate_orientations, ('random',), dict(data='random', Nbase=5000)),
    ):
        bound = inspect.signature(func).bind(*args)
        bound.apply_defaults()
        assert {k: bound.arguments[k] for k in expected} == expected


def test_analysis_import_isolation():
    # A fresh interpreter keeps pytest collection from hiding import side effects.
    code = """
import sys
import kanapy.analysis
for name in ('orix', 'matplotlib.pyplot', 'pyvista', 'tkinter',
             'kanapy.voxel', 'kanapy.tet', 'kanapy.core.api'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, '-c', code], check=True)
