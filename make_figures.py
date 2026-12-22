"""Redraw the three figures of the ICCS paper into figures/, and two supplementary figures (Python 3.8+).

    python make_figures.py

Fig. 1  figures/fig_types.pdf   figures/plot_types.py          (simulated patterns, seed 1)
Fig. 2  figures/fig_cd.pdf      benchmark/make_fig2_cd.py      (computed from the raw stream results)
Fig. 3  figures/DSAD_U_X.pdf    motion/plot_fig3.py            (uses motion/U1.npy)
Supplementary (not in the ICCS version):
        figures/supplementary/DSADS_U_X.pdf  motion/plot.py      (adds the walking record, motion/X2.npy)
        figures/supplementary/fig_daily.pdf  mobility/plot_daily.py (needs mobility/taxi.csv: python data/fetch_data.py taxi)

Each script runs on a temporary copy of its folder, so nothing in the repository is overwritten except figures/*.pdf.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
ENV = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
ENV.pop('PYTHONSAFEPATH', None)          # the scripts import modules that sit next to them


def run_copy(folder, script, outputs, args=(), dest=None):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / folder.name
        shutil.copytree(str(folder), str(work), ignore=shutil.ignore_patterns('__pycache__'))
        subprocess.run([sys.executable, script] + list(args), cwd=str(work), env=ENV, check=True)
        for name in outputs:
            target = (dest or FIG) / name
            shutil.copy(str(work / name), str(target))
            print('wrote', target.relative_to(ROOT))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    from unpack_data import unpack
    unpack(verbose=False)                # stored raw results are kept as zip files
    FIG.mkdir(exist_ok=True)
    SUP = FIG / 'supplementary'
    SUP.mkdir(exist_ok=True)
    run_copy(FIG, 'plot_types.py', ['fig_types.pdf'])
    subprocess.run([sys.executable, 'make_fig2_cd.py', str(FIG / 'fig_cd.pdf')],
                   cwd=str(ROOT / 'benchmark'), env=ENV, check=True)
    run_copy(ROOT / 'motion', 'plot_fig3.py', ['DSAD_U_X.pdf'])
    run_copy(ROOT / 'motion', 'plot.py', ['DSADS_U_X.pdf'], dest=SUP)
    if (ROOT / 'mobility' / 'taxi.csv').exists():
        run_copy(ROOT / 'mobility', 'plot_daily.py', ['fig_daily.pdf'], dest=SUP)
    else:
        print('supplementary mobility figure skipped: mobility/taxi.csv is missing. Run: python data/fetch_data.py taxi')
