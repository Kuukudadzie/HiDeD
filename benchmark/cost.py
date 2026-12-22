"""Run time per chunk of every detector on the controlled benchmark (reference N=300, chunk n=100).

Chunk scoring is timed on one process (median of 30 chunks). Run when the machine is otherwise idle.
->  work_go_no_go_2/cost.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))
from core import Scorer, synthetic_cov  # noqa: E402
from run_extension import gaussian  # noqa: E402
from run_go_no_go import DPair  # noqa: E402
from run_go_no_go_2 import XiPair  # noqa: E402
from copula_pair import CPair, HPair  # noqa: E402

GROUPS = {'KS-max': 'KS-max', 'MMD': 'global', 'Energy': 'global', 'Pair-Energy': 'Pair-Energy',
          'Pearson-max': 'Pearson-max', 'Spearman-max': 'Spearman-max', 'HRDD': 'HRDD', 'LHRD': 'rank'}


def main(reps=30):
    rows = []
    for d in [20, 40, 80]:
        rng = np.random.default_rng(d)
        R = gaussian(rng, 300, synthetic_cov(d))
        chunks = [gaussian(rng, 100, synthetic_cov(d)) for _ in range(reps)]
        sc = Scorer(R, 1)
        dp = DPair(R, 2, 100); xp = XiPair(R, 3, 100); hp = HPair(R, 4, 100); cp = CPair(R, 5, 100)
        for m, g in GROUPS.items():
            sc.compute(chunks[0], g)
            ts = []
            for X in chunks:
                t0 = time.perf_counter(); sc.compute(X, g); ts.append(time.perf_counter() - t0)
            rows.append(dict(d=d, method=m, ms_per_chunk=1000 * np.median(ts)))
        for m, f in {'D-max': dp.z, 'xi-max': xp.z, 'H-max': hp.z, 'C-max': cp.z}.items():
            ts = []
            for X in chunks:
                t0 = time.perf_counter(); f(X); ts.append(time.perf_counter() - t0)
            rows.append(dict(d=d, method=m, ms_per_chunk=1000 * np.median(ts)))
        dep = sum(r['ms_per_chunk'] for r in rows if r['d'] == d and r['method'] in ('LHRD', 'Spearman-max', 'D-max', 'xi-max'))
        rows.append(dict(d=d, method='LHRD-Dep', ms_per_chunk=dep))
        h = [r['ms_per_chunk'] for r in rows if r['d'] == d and r['method'] == 'H-max'][0]
        rows.append(dict(d=d, method='LHRD-Dep5', ms_per_chunk=dep + h))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'work_go_no_go_2' / 'cost.csv', index=False)
    print(out.pivot(index='method', columns='d', values='ms_per_chunk').round(1))


if __name__ == '__main__':
    main()
