"""Ablation of LHRD-Dep on the controlled pair benchmark (the test-2 chunks).

Each variant removes one part; the removed share of the 0.01 budget is redistributed proportionally, and the
part cutoffs are recomputed with empirical_cut on the same calibration null chunks of test 2. Part scores of
the test chunks: LHRD and Spearman-max from work_go_no_go_2/test_raw.csv, D-max and xi-max from
work_go_no_go_2/map_raw.csv. The full variant must reproduce the stored LHRD+S+D+Xi alarms exactly.

Run: python ablation.py  ->  work_go_no_go_2/ablation_raw.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))
import run_study as rs  # noqa: E402

W = HERE / 'work_go_no_go_2'
RD = dict(keep_default_na=False, na_values=[''])
COLS = {'L': 'LHRD', 'S': 'Spearman-max', 'D': 'Dmax', 'X': 'Ximax'}
FULL = dict(L=0.4, S=0.2, D=0.2, X=0.2)
VARIANTS = {'LHRD-Dep (full)': FULL,
            'without LHRD': {k: v for k, v in FULL.items() if k != 'L'},
            'without Spearman': {k: v for k, v in FULL.items() if k != 'S'},
            'without D': {k: v for k, v in FULL.items() if k != 'D'},
            'without xi': {k: v for k, v in FULL.items() if k != 'X'},
            'LHRD only': dict(L=1.0)}
ALPHA = 0.01


def main():
    null = pd.read_csv(W / 'null_raw.csv')
    t = pd.read_csv(W / 'test_raw.csv', **RD)
    mp = pd.read_csv(W / 'map_raw.csv', **RD)
    key = ['part', 'reference', 'd', 'rep', 'chunk']
    sc = t[t.method.isin(['LHRD', 'Spearman-max'])].pivot_table(index=key, columns='method', values='score').reset_index()
    sc = sc.merge(mp[key + ['case', 'Dmax', 'Ximax']], on=key)
    assert len(sc) == len(mp)
    rows = []
    for name, shares in VARIANTS.items():
        tot = sum(shares.values())
        for d in [20, 40, 80]:
            cal = null[(null.stage == 'calibration') & (null.d == d)]
            val = null[(null.stage == 'validation') & (null.d == d)]
            cut = {k: rs.empirical_cut(cal[cal.method == COLS[k]].score, ALPHA * s / tot) for k, s in shares.items()}
            vv = val.pivot_table(index=['rep', 'chunk'], columns='method', values='score')
            null_rate = np.any([vv[COLS[k]].values > cut[k] for k in cut], axis=0).mean()
            s = sc[sc.d == d]
            alarm = np.any([s[COLS[k]].values > cut[k] for k in cut], axis=0)
            rows.append(pd.DataFrame(dict(variant=name, d=d, part=s.part.values, reference=s.reference.values, case=s.case.values,
                                          rep=s.rep.values, chunk=s.chunk.values, detected=alarm.astype(int), null_rate=null_rate)))
    ab = pd.concat(rows, ignore_index=True)
    full = ab[ab.variant == 'LHRD-Dep (full)'].sort_values(['part', 'reference', 'd', 'rep', 'chunk']).detected.values
    ref = t[t.method == 'LHRD+S+D+Xi'].sort_values(['part', 'reference', 'd', 'rep', 'chunk']).detected.values
    assert (full == ref).all(), 'full variant does not reproduce LHRD+S+D+Xi'
    ab.to_csv(W / 'ablation_raw.csv', index=False)
    print('ablation: full variant reproduces the stored alarms of all', len(ref), 'chunks')


if __name__ == '__main__':
    main()
