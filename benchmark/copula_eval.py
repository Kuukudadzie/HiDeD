"""Evaluate LHRD-Dep variants with the copula component on the controlled benchmark (output of copula_prototype.py).

Every variant is a weighted Bonferroni combination as in the paper: alarm if max_k T_k / q_k > 1, with q_k the
empirical (1 - w_k * 0.01) cutoff of component k on the calibration null samples of the same dimension. False-alarm
rates are measured on the independent validation null samples. Detection is averaged per case over 3 x 160
references, then over the cases of each group (groups of Table 2 of the paper, plus the Part B shape changes and the
new mirrored relations).
Output: work_copula/variants.csv, work_copula/variants_by_case.csv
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

W = HERE / 'work_copula'
G2 = HERE / 'work_go_no_go_2'
A = 0.01
K = ['part', 'reference', 'd', 'rep', 'chunk', 'case']
VARIANTS = {
    'LHRD only': {'L': 1.0},
    'Chatterjee only': {'X': 1.0},
    'Copula only': {'C': 1.0},
    'LHRD-Dep (L,S,D,xi)': {'L': .4, 'S': .2, 'D': .2, 'X': .2},
    'L,S,D,xi,C': {'L': .4, 'S': .15, 'D': .15, 'X': .15, 'C': .15},
    'L,S,xi,C (C for D)': {'L': .4, 'S': .2, 'X': .2, 'C': .2},
    'L,S,C': {'L': .4, 'S': .3, 'C': .3},
    'L,C': {'L': .5, 'C': .5},
    'Cell-count only': {'H': 1.0},
    'L,S,D,xi,H': {'L': .4, 'S': .15, 'D': .15, 'X': .15, 'H': .15},
    'L,S,xi,H (H for D)': {'L': .4, 'S': .2, 'X': .2, 'H': .2},
    'L,S,H': {'L': .4, 'S': .3, 'H': .3},
    'L,H': {'L': .5, 'H': .5},
    'Hoeffding only': {'D': 1.0},
    'L,xi': {'L': .5, 'X': .5},
    'L,S,xi': {'L': .4, 'S': .3, 'X': .3},
    'L,D,xi': {'L': .4, 'D': .3, 'X': .3},
    'L,xi,H': {'L': .4, 'X': .3, 'H': .3},
    'L,S,xi,H': {'L': .4, 'S': .2, 'X': .2, 'H': .2},
}
GROUPS = {
    'Marginal': ['marginal-one', 'marginal-shared', 'scale-one'],
    'Linear': ['drop-one', 'reverse-one', 'drop-two-disjoint', 'drop-two-overlap', 'new-monitored'],
    'X-shape': ['nonlinear-monitored'],
    'U/cosine': ['nl-u-monitored', 'nl-u-unmonitored', 'nl-cos2-monitored', 'nl-cos2-unmonitored', 'nl-cos3-monitored',
                 'nl-cos3-unmonitored'],
    'Hidden appears': ['nonlinear-monitored', 'nonlinear-unmonitored', 'nl-u-monitored', 'nl-u-unmonitored',
                       'nl-cos2-monitored', 'nl-cos2-unmonitored', 'nl-cos3-monitored', 'nl-cos3-unmonitored'],
    'Unmonitored': ['new-unmonitored', 'nonlinear-unmonitored', 'nl-u-unmonitored', 'nl-cos2-unmonitored',
                    'nl-cos3-unmonitored', 'nl-sin1-unmonitored'],
    'Weak (c=0.8, 0.6)': ['nl-x-monitored-c0.8', 'nl-u-monitored-c0.8', 'nl-cos2-monitored-c0.8', 'nl-x-monitored-c0.6',
                          'nl-u-monitored-c0.6', 'nl-cos2-monitored-c0.6'],
    'Shape (pair 3,4)': ['shape-mixture', 'shape-clayton'],
    'Mixed': ['mixed', 'mixed-scale', 'mixed-incident', 'mixed-two-shift', 'mixed-nonlinear'],
    'B: weaken/vanish': ['u-weaken', 'u-vanish', 'cos2-weaken', 'cos2-vanish'],
    'B: relation swap': ['u-to-x', 'u-to-cos2', 'cos2-to-u'],
    'N: mirrored (new)': ['u-to-invu', 'cos2-to-invcos2'],
}


NA = dict(keep_default_na=False, na_values=[''])     # the case name 'null' must not become NaN


def load():
    null = pd.read_csv(G2 / 'null_raw.csv', **NA)
    nm = {'LHRD': 'L', 'Spearman-max': 'S', 'Dmax': 'D', 'Ximax': 'X'}
    null = null[null.method.isin(nm)].assign(m=lambda x: x.method.map(nm))
    null = null.pivot_table(index=['stage', 'd', 'rep', 'chunk'], columns='m', values='score').reset_index()
    null = null.merge(pd.read_csv(W / 'null_C.csv', **NA)[['stage', 'd', 'rep', 'chunk', 'C', 'H']], on=['stage', 'd', 'rep', 'chunk'])
    mp = pd.read_csv(G2 / 'map_raw.csv', **NA).rename(columns={'Dmax': 'D', 'Ximax': 'X'})
    te = pd.read_csv(G2 / 'test_raw.csv', **NA)
    L = te[te.method == 'LHRD'][K + ['score']].rename(columns={'score': 'L'})
    full = te[te.method == 'LHRD+S+D+Xi'][K + ['detected']].rename(columns={'detected': 'stored_dep'})
    tc = pd.read_csv(W / 'test_C.csv', **NA)
    t = mp[K + ['S', 'D', 'X']].merge(L, on=K).merge(full, on=K).merge(tc[K + ['C', 'C_top1', 'H', 'H_top1']], on=K)
    assert len(t) == len(mp) == len(tc), (len(t), len(mp), len(tc))
    new = pd.read_csv(W / 'new_cases.csv', **NA)
    t = pd.concat([t, new[K + ['L', 'S', 'D', 'X', 'C', 'C_top1', 'H', 'H_top1']]], ignore_index=True)
    return null, t


def evaluate(null, t, w):
    det = np.zeros(len(t), bool); fa = {}
    for d in sorted(t.d.unique()):
        cal = null[(null.stage == 'calibration') & (null.d == d)]; val = null[(null.stage == 'validation') & (null.d == d)]
        q = {k: rs.empirical_cut(cal[k].values, wk * A) for k, wk in w.items()}
        f = lambda df: np.max([df[k].values / q[k] for k in w], axis=0) > 1
        m = (t.d == d).values
        det[m] = f(t[m]); fa[d] = f(val).mean()
    return det, fa


def main():
    null, t = load()
    rows, bycase = [], []
    for name, w in VARIANTS.items():
        det, fa = evaluate(null, t, w)
        t['det'] = det
        if name == 'LHRD-Dep (L,S,D,xi)':
            s = t.dropna(subset=['stored_dep'])
            print('reproduces stored LHRD-Dep decisions on %d chunks: %.4f' % (len(s), (s.det == s.stored_dep).mean()))
        per_case = t[t.case != 'null'].groupby('case').det.mean()
        bycase.append(per_case.rename(name))
        r = dict(variant=name, FA_validation=np.mean(list(fa.values())))
        for g, cs in GROUPS.items():
            r[g] = per_case.reindex(cs).mean()
        r['All Part A'] = per_case.reindex([c for c in per_case.index if c in set(t[t.part == 'A'].case)]).mean()
        r['Part B (all)'] = per_case.reindex(GROUPS['B: weaken/vanish'] + GROUPS['B: relation swap']).mean()
        rows.append(r)
    res = pd.DataFrame(rows).set_index('variant')
    res.to_csv(W / 'variants.csv'); pd.concat(bycase, axis=1).to_csv(W / 'variants_by_case.csv')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(res.T.round(3).to_string())


if __name__ == '__main__':
    main()
