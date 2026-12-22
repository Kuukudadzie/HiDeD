"""Go/no-go test 2: LHRD + Spearman + Hoeffding's D + Chatterjee's xi. Protocol: PROTOCOL_go_no_go_2.md.

Run (Spyder: open RUN_ME_go_no_go_2.py and press Run; or):  python run_go_no_go_2.py [--jobs N]
Output: work_go_no_go_2/ (protocol.json, cutoffs.json, null_raw.csv, test_raw.csv)
"""
import argparse
import hashlib
import json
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

from core import Scorer, synthetic_cov, METHODS, PAIR_METHODS, BACKEND  # noqa: E402
import run_study as rs  # noqa: E402
from run_extension import PART_A, PART_B, current_part_a, current_part_b, part_b_sample, gaussian, frozen_thresholds  # noqa: E402
from run_go_no_go import DPair, run_parallel, batches  # noqa: E402
from chatterjee import xi_sym  # noqa: E402

W = HERE / 'work_go_no_go_2'
CFG = dict(dims=[20, 40, 80], ref_n=300, chunk_n=100,
           calibration=dict(seed=2620000, refs=80, chunks=40), validation=dict(seed=2720000, refs=60, chunks=40),
           test_a=dict(seed=2820000, refs=160), test_b=dict(seed={'u': 2920000, 'cos2': 3020000}, refs=160),
           sd_subsamples=50, sd_floor_fraction_of_median=0.5,
           budget=dict(L=0.004, S=0.002, D=0.002, X=0.002))
FIRST = {'LHRD+S+D+Xi': 'LHRD', 'LHRDm+S+D+Xi': 'LHRD-no-pairs', 'KS+S+D+Xi': 'KS-max'}
FIRST_KEY = {'LHRD': 'L', 'LHRD-no-pairs': 'Lm', 'KS-max': 'K'}


class XiPair:
    """z_ab = |xi_chunk - xi_ref| / s_ab for all pairs a < b; xi_ref and s from subsamples of chunk size."""

    def __init__(self, R, seed, n_chunk):
        d = R.shape[1]
        self.iu = np.triu_indices(d, 1)
        self.pairs = np.column_stack(self.iu)
        rng = np.random.default_rng(seed)
        sub = np.array([xi_sym(R[rng.choice(len(R), n_chunk, replace=False)])[self.iu] for _ in range(CFG['sd_subsamples'])])
        self.ref = sub.mean(0)
        s = sub.std(0, ddof=1)
        self.s = np.maximum(s, CFG['sd_floor_fraction_of_median'] * np.median(s))

    def z(self, X):
        return np.abs(xi_sym(X)[self.iu] - self.ref) / self.s


def setup(R, seed):
    return Scorer(R, seed + 17000), DPair(R, seed + 29000, CFG['chunk_n']), XiPair(R, seed + 31000, CFG['chunk_n'])


def null_job(stage, d, reps):
    out = W / 'checkpoints' / f'{stage}_d{d}_r{reps[0]}-{reps[-1]}.json'
    if out.exists():
        return json.loads(out.read_text())
    c = CFG[stage]
    rows = []
    for rep in reps:
        seed = c['seed'] + rep
        rng = np.random.default_rng(seed)
        R = gaussian(rng, CFG['ref_n'], synthetic_cov(d))
        sc, dp, xp = setup(R, seed)
        for k in range(c['chunks']):
            X = gaussian(rng, CFG['chunk_n'], synthetic_cov(d))
            v, _ = sc.compute(X, 'rank'); ks, _ = sc.compute(X, 'KS-max'); sp, _ = sc.compute(X, 'Spearman-max')
            vals = {'LHRD': v['LHRD'], 'LHRD-no-pairs': v['LHRD-no-pairs'], 'KS-max': ks['KS-max'],
                    'Spearman-max': sp['Spearman-max'], 'Dmax': float(dp.z(X).max()), 'Ximax': float(xp.z(X).max())}
            rows += [dict(stage=stage, d=d, rep=rep, chunk=k, method=m, score=s) for m, s in vals.items()]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def cutoffs_from(cal):
    b = CFG['budget']
    cut = {}
    for d in CFG['dims']:
        c = cal[cal.d == d]
        f = lambda m, r: rs.empirical_cut(c[c.method == m].score, r)
        cut[str(d)] = dict(L=f('LHRD', b['L']), Lm=f('LHRD-no-pairs', b['L']), K=f('KS-max', b['L']),
                           S=f('Spearman-max', b['S']), D=f('Dmax', b['D']), X=f('Ximax', b['X']))
    return cut


def combined(vals, c):
    """{detector: (alarm, score, dominant part)}; score = largest score/cutoff ratio."""
    common = {'S': vals['Spearman-max'] / c['S'], 'D': vals['Dmax'] / c['D'], 'X': vals['Ximax'] / c['X']}
    res = {}
    for m, first in FIRST.items():
        ratios = dict(common, first=vals[first] / c[FIRST_KEY[first]])
        dom = max(ratios, key=ratios.get)
        res[m] = (ratios[dom] > 1, ratios[dom], dom)
    return res


def test_job(part, ref_kind, d, reps, h, cut):
    out = W / 'checkpoints' / f'test{part}_{ref_kind}_d{d}_r{reps[0]}-{reps[-1]}.json'
    if out.exists():
        return json.loads(out.read_text())
    rows = []
    for rep in reps:
        if part == 'A':
            seed = CFG['test_a']['seed'] + rep
            rng = np.random.default_rng(seed)
            R = gaussian(rng, CFG['ref_n'], synthetic_cov(d)); cases = PART_A
        else:
            seed = CFG['test_b']['seed'][ref_kind] + rep
            rng = np.random.default_rng(seed)
            R = part_b_sample(rng, CFG['ref_n'], d, ref_kind, 0.95); cases = PART_B[ref_kind]
        sc, dp, xp = setup(R, seed)
        selected = set(map(tuple, sc.pairs.tolist()))
        for i, case in enumerate(cases):
            if part == 'A':
                X, truth, changed, strength = current_part_a(rng, CFG['chunk_n'], d, case, sc.pairs)
            else:
                X, truth, strength = current_part_b(rng, CFG['chunk_n'], d, ref_kind, case); changed = []
            vals, infos = rs.all_scores(sc, X)
            zd, zx = dp.z(X), xp.z(X)
            vals['Dmax'], vals['Ximax'] = float(zd.max()), float(zx.max())
            truthset = set(map(tuple, truth))
            base = dict(part=part, reference=ref_kind, d=d, rep=rep, seed=seed, chunk=i, case=case, strength=strength,
                        n_true_pairs=len(truth), target_monitored=(int((9, 10) in selected) if part == 'B' else np.nan))
            rank = {'first_LHRD': [tuple(sc.pairs[j]) for j in np.argsort(-infos['LHRD']['pair'], kind='stable')],
                    'S': [tuple(sc.pairs[j]) for j in np.argsort(-infos['Spearman-max']['pair'], kind='stable')],
                    'D': [tuple(dp.pairs[j]) for j in np.argsort(-zd, kind='stable')],
                    'X': [tuple(xp.pairs[j]) for j in np.argsort(-zx, kind='stable')]}
            for m in METHODS:
                alarm = vals[m] > h[str(d)][m]
                row = dict(base, method=m, score=vals[m], detected=int(alarm))
                if m in PAIR_METHODS and truth:
                    rk = [tuple(sc.pairs[j]) for j in np.argsort(-infos[m]['pair'], kind='stable')]
                    top = int(rk[0] in truthset); row.update(pair_top1=top, joint_top1=int(alarm) * top)
                rows.append(row)
            for m, (alarm, score, dom) in combined(vals, cut[str(d)]).items():
                row = dict(base, method=m, score=score, detected=int(alarm), dominant=dom)
                if truth:
                    if dom == 'first':
                        rk = rank['first_LHRD'] if m == 'LHRD+S+D+Xi' else None   # marginal parts give no pair ranking
                    else:
                        rk = rank[dom]
                    top = int(rk is not None and rk[0] in truthset)
                    row.update(pair_top1=top, joint_top1=int(alarm) * top)
                rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    files = ['core.py', 'pyscores.py', 'hoeffding.py', 'chatterjee.py', 'extension_cases.py', 'run_extension.py',
             'run_go_no_go.py', 'run_go_no_go_2.py', 'PROTOCOL_go_no_go_2.md']
    (W / 'protocol.json').write_text(json.dumps(dict(CFG, backend=BACKEND,
        sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in files}), indent=1))
    print(f'backend {BACKEND}; {a.jobs} processes', flush=True)
    jobs = [(st, d, b) for st in ['calibration', 'validation'] for d in CFG['dims'] for b in batches(CFG[st]['refs'])]
    null = pd.DataFrame(run_parallel(null_job, jobs, a.jobs, 'calibration+validation'))
    null.to_csv(W / 'null_raw.csv', index=False)
    cut = cutoffs_from(null[null.stage == 'calibration'])
    (W / 'cutoffs.json').write_text(json.dumps(cut, indent=1))
    h = frozen_thresholds()
    jobs = [('A', 'gauss', d, b, h, cut) for d in CFG['dims'] for b in batches(CFG['test_a']['refs'])]
    jobs += [('B', k, d, b, h, cut) for k in PART_B for d in CFG['dims'] for b in batches(CFG['test_b']['refs'])]
    test = pd.DataFrame(run_parallel(test_job, jobs, a.jobs, 'test'))
    test.to_csv(W / 'test_raw.csv', index=False)
    print('done ->', W / 'test_raw.csv', flush=True)


if __name__ == '__main__':
    main()
