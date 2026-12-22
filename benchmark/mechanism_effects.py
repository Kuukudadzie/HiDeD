"""What LHRD's linear (Hadamard) views see of a dependence change (Table 1 of the paper).

For one pair of standard normal features, a reference distribution P and a current distribution Q, the two views
u = (x + y)/sqrt(2) and v = (x - y)/sqrt(2) are computed, and for each view the population Mann-Whitney effects
    location   |2A - 1|,  A = P(V_Q > V_P) + 0.5 P(V_Q = V_P)
    dispersion |2A - 1|   on |V - median_P(V)|
are estimated by Monte Carlo with 400,000 rows from each distribution. For comparison, the null distribution of
the location effect of one view for a chunk of n = 100 rows against a reference of N = 300 rows is simulated
(20,000 draws): its mean and 99th percentile.

Run: python mechanism_effects.py  ->  work_extension/mechanism_effects.csv, work_extension/population_check.txt
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
from extension_cases import nonlinear_y, gaussian_pair, shape_pair, check_population  # noqa: E402

ROWS = 400_000
SEED = 20261201


def effect(ref, cur):
    """|2A - 1| of the Mann-Whitney statistic of cur against ref (ties counted one half)."""
    r = rankdata(np.concatenate([ref, cur]))
    n, m = len(cur), len(ref)
    A = (r[m:].sum() - n * (n + 1) / 2) / (n * m)
    return abs(2 * A - 1)


def view_effects(xr, yr, xc, yc):
    out = {}
    for name, sign in [('sum', 1.0), ('diff', -1.0)]:
        vr = (xr + sign * yr) / np.sqrt(2); vc = (xc + sign * yc) / np.sqrt(2)
        med = np.median(vr)
        out[name + ' location'] = effect(vr, vc)
        out[name + ' dispersion'] = effect(np.abs(vr - med), np.abs(vc - med))
    return out


def main():
    rng = np.random.default_rng(SEED)
    nulls = [effect(rng.standard_normal(300), rng.standard_normal(100)) for _ in range(20000)]
    null_mean, null_q99 = float(np.mean(nulls)), float(np.quantile(nulls, 0.99))
    rows = []
    for kind in ['x', 'u', 'cos2', 'cos3', 'sin1']:
        for c in [0.95, 0.8]:
            xr = rng.standard_normal(ROWS); yr = rng.standard_normal(ROWS)          # independent reference
            xc = rng.standard_normal(ROWS); yc = nonlinear_y(rng, xc, kind, c)      # relation appears
            rows.append(dict(change='independent -> %s (c=%s)' % (kind, c), **view_effects(xr, yr, xc, yc)))
    xr, yr = gaussian_pair(rng, ROWS, 0.6)
    xc, yc = rng.standard_normal(ROWS), rng.standard_normal(ROWS)
    rows.append(dict(change='Gaussian rho 0.6 -> 0 (drop-one)', **view_effects(xr, yr, xc, yc)))
    for kind in ['mixture', 'clayton']:
        xr, yr = gaussian_pair(rng, ROWS, 0.6)
        xc, yc = shape_pair(rng, ROWS, kind)
        rows.append(dict(change='Gaussian rho 0.6 -> %s' % kind, **view_effects(xr, yr, xc, yc)))
    out = pd.DataFrame(rows).round(3).assign(null_mean=round(null_mean, 3), null_q99=round(null_q99, 3))
    (HERE / 'work_extension').mkdir(exist_ok=True)
    out.to_csv(HERE / 'work_extension' / 'mechanism_effects.csv', index=False)
    print(out.to_string(index=False))
    pc = pd.DataFrame(check_population())
    (HERE / 'work_extension' / 'population_check.txt').write_text(pc.round(3).to_string(index=False) + '\n')
    print(pc.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
