"""Correlation check for the injected nonlinear-dependence streams on the original feature scales.

The hidden streams redraw feature b from its own marginal so that its copula with feature a becomes X-, U- or
cosine-shaped (hidden_streams.decoupled_stream). Spearman's correlation of (a, b) is zero by symmetry of the copula,
but Pearson's correlation on the original scales need not be zero when the marginals are skewed. This script
measures both, for every ordered pair (a, b) of every pool and each relation, with the exact generator of the
streams (same ECDF with random tie-breaking, same partner construction, c = 0.95), on M rows per pair.
Before the change a and b are independent (decoupled), so both correlations are exactly zero in the population.

Output: work_matched/pearson_check.csv (one row per pool, pair and relation) and pearson_check_summary.csv.
Monte Carlo standard error of a correlation near zero: about 1/sqrt(M) = 0.0022 for M = 200000.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))

import run_study as rs  # noqa: E402
import stream_dep as sd  # noqa: E402
import hidden_streams as hs  # noqa: E402
from driftbench.datasets import load_pool  # noqa: E402

M = 200000
SEED = 20261205
OUT = HERE / 'work_matched'


def pair_rows(ds, rng):
    data, label = load_pool(ds)
    feats = [f for f in data.columns if f != label]
    X = data[feats].to_numpy(dtype=float); N, d = X.shape
    rows = []
    for a in range(d):
        sa = np.sort(X[:, a])
        for b in range(d):
            if a == b:
                continue
            sb = np.sort(X[:, b])
            xa = X[rng.integers(0, N, size=M), a]
            lo = np.searchsorted(sa, xa, 'left'); hi = np.searchsorted(sa, xa, 'right')
            u = (lo + rng.random(M) * (hi - lo) + .5) / (N + 1)          # = decoupled_stream.ecdf_a
            for kind in hs.HCFG['actions']:
                z = sd._relation(rng, u, kind, hs.HCFG['c'])
                v = stats.norm.cdf(z)
                xb = sb[np.minimum((v * N).astype(int), N - 1)]          # = decoupled_stream partner
                rows.append(dict(dataset=ds, a=a, b=b, relation=kind,
                                 pearson=float(np.corrcoef(xa, xb)[0, 1]),
                                 spearman=float(stats.spearmanr(xa, xb)[0]),
                                 skew_a=float(stats.skew(X[:, a])), skew_b=float(stats.skew(X[:, b]))))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in rs.CFG['source_datasets']:
        rows += pair_rows(ds, rng)
        print('pearson check', ds, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'pearson_check.csv', index=False)
    g = df.assign(abs_p=df.pearson.abs(), abs_s=df.spearman.abs()).groupby(['dataset', 'relation'])
    summ = g.agg(pairs=('abs_p', 'size'), median_abs_pearson=('abs_p', 'median'), q90_abs_pearson=('abs_p', lambda x: x.quantile(.9)),
                 max_abs_pearson=('abs_p', 'max'), max_abs_spearman=('abs_s', 'max')).reset_index()
    tot = df.assign(abs_p=df.pearson.abs(), abs_s=df.spearman.abs()).groupby('relation').agg(
        pairs=('abs_p', 'size'), median_abs_pearson=('abs_p', 'median'), q90_abs_pearson=('abs_p', lambda x: x.quantile(.9)),
        max_abs_pearson=('abs_p', 'max'), max_abs_spearman=('abs_s', 'max')).reset_index().assign(dataset='all')
    summ = pd.concat([summ, tot], ignore_index=True)
    summ.to_csv(OUT / 'pearson_check_summary.csv', index=False)
    print(summ.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
