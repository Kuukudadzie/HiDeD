"""Row-order sensitivity of the dependence components on real data with ties (reviewer request).

Chatterjee's xi breaks ties in the conditioning feature by row order (stable sort); Spearman, Hoeffding's D and the
cell-count component H use average ranks and do not depend on row order. For every pool, 20 stationary streams of the
standard benchmark (validation seeds 820000+), base reference and the first 10 chunks: each chunk is scored as given
and under 30 random row permutations. Reported per pool and component: the share of pairs with ties in the
conditioning feature, the median and maximum absolute change of the component score (max over pairs of z), and the
fraction of (chunk, permutation) cases in which the component's exceedance of its LHRD-Dep5 cutoff q_k changes.
Output: work_dep5/tie_permutation.csv
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))
import dep5  # noqa: E402
from driftbench.inject import Scenario  # noqa: E402

PERMS, STREAMS, CHUNKS, SEED = 30, 20, 10, 20261207


def main():
    cal = json.loads((HERE / 'work_dep5' / 'standard' / 'calibration.json').read_text())['LHRD-Dep5']
    rng = np.random.default_rng(SEED); rows = []
    for ds in dep5.DATASETS:
        q = cal[ds]['q']; dif = {k: [] for k in 'SDXH'}; flip = {k: [] for k in 'SDXH'}; tie_share = []
        for rep in range(STREAMS):
            c = dep5.stationary('standard', ds, 'validation', rep)
            objs = {'D': c._obj(c.dp, dep5.DPair, (-1, 0), 12000), 'X': c._obj(c.xp, dep5.XiPair, (-1, 0), 14000),
                    'H': c._obj(c.hp, dep5.HPair, (-1, 0), 16000)}
            sc = c.ref((-1, 0))
            for t in range(CHUNKS):
                X = c.chunks[t]
                tie_share.append(float(np.mean([len(np.unique(X[:, j])) < len(X) for j in range(X.shape[1])])))
                f = {'S': lambda Y: float(sc.compute(Y, 'Spearman-max')[0]['Spearman-max'])}
                for k, o in objs.items():
                    f[k] = (lambda o: (lambda Y: float(o.z(Y).max())))(o)
                base = {k: g(X) for k, g in f.items()}
                for _ in range(PERMS):
                    Y = X[rng.permutation(len(X))]
                    for k, g in f.items():
                        v = g(Y); dif[k].append(abs(v - base[k])); flip[k].append(int((v > q[k]) != (base[k] > q[k])))
        for k in 'SDXH':
            rows.append(dict(dataset=ds, component=k, features_with_ties=float(np.mean(tie_share)),
                             median_abs_change=float(np.median(dif[k])), max_abs_change=float(np.max(dif[k])),
                             exceedance_flip_rate=float(np.mean(flip[k])), cases=len(flip[k])))
        print('tie permutation', ds, flush=True)
    out = pd.DataFrame(rows); out.to_csv(HERE / 'work_dep5' / 'tie_permutation.csv', index=False)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
