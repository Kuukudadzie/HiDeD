"""Go/no-go test of LHRD with Hoeffding's D for pairs. Protocol: PROTOCOL_go_no_go.md (fixed before running).

Stages: calibration -> cutoffs -> validation (null rates) -> test (Part A and Part B).
Run (Spyder: open RUN_ME_go_no_go.py and press Run; or):  python run_go_no_go.py [--jobs N] [--quick]
Output: work_go_no_go/ (protocol.json, cutoffs.json, null_raw.csv, test_raw.csv)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))

from core import Scorer, synthetic_cov, METHODS, PAIR_METHODS, BACKEND  # noqa: E402
import run_study as rs  # noqa: E402
from run_extension import (PART_A, PART_B, current_part_a, current_part_b, part_b_sample, gaussian,  # noqa: E402
                           frozen_thresholds)
from hoeffding import hoeffding_all  # noqa: E402

W = HERE / 'work_go_no_go'
CFG = dict(dims=[20, 40, 80], ref_n=300, chunk_n=100,
           calibration=dict(seed=2120000, refs=40, chunks=40), validation=dict(seed=2220000, refs=60, chunks=40),
           test_a=dict(seed=2320000, refs=160), test_b=dict(seed={'u': 2420000, 'cos2': 2520000}, refs=160),
           sd_subsamples=50, sd_floor_fraction_of_median=0.5, part_rate=0.005, single_rate=0.01)
NEW = ['Dmax', 'LHRD+D', 'LHRDm+D', 'KS-max+D']


class DPair:
    """z_ab = |D_chunk - D_ref| / s_ab for all pairs a < b (see protocol)."""

    def __init__(self, R, seed, n_chunk):
        d = R.shape[1]
        self.iu = np.triu_indices(d, 1)
        self.pairs = np.column_stack(self.iu)
        self.ref = hoeffding_all(R)[self.iu]
        rng = np.random.default_rng(seed)
        sub = np.array([hoeffding_all(R[rng.choice(len(R), n_chunk, replace=False)])[self.iu]
                        for _ in range(CFG['sd_subsamples'])])
        s = sub.std(0, ddof=1)
        self.s = np.maximum(s, CFG['sd_floor_fraction_of_median'] * np.median(s))

    def z(self, X):
        return np.abs(hoeffding_all(X)[self.iu] - self.ref) / self.s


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
        sc = Scorer(R, seed + 17000)
        dp = DPair(R, seed + 29000, CFG['chunk_n'])
        for k in range(c['chunks']):
            X = gaussian(rng, CFG['chunk_n'], synthetic_cov(d))
            v, _ = sc.compute(X, 'rank')
            ks, _ = sc.compute(X, 'KS-max')
            vals = {'LHRD': v['LHRD'], 'LHRD-no-pairs': v['LHRD-no-pairs'], 'KS-max': ks['KS-max'], 'Dmax': float(dp.z(X).max())}
            rows += [dict(stage=stage, d=d, rep=rep, chunk=k, method=m, score=s) for m, s in vals.items()]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def cutoffs_from(cal):
    cut = {}
    for d in CFG['dims']:
        c = cal[cal.d == d]
        f = lambda m, r: rs.empirical_cut(c[c.method == m].score, r)
        cut[str(d)] = dict(L=f('LHRD', CFG['part_rate']), Lm=f('LHRD-no-pairs', CFG['part_rate']),
                           K=f('KS-max', CFG['part_rate']), D=f('Dmax', CFG['part_rate']), D0=f('Dmax', CFG['single_rate']))
    return cut


def combined(vals, c):
    """Alarm and score (largest score/cutoff ratio) of the new detectors; which part dominates."""
    rD, rD0 = vals['Dmax'] / c['D'], vals['Dmax'] / c['D0']
    parts = {'LHRD+D': (vals['LHRD'] / c['L'], rD), 'LHRDm+D': (vals['LHRD-no-pairs'] / c['Lm'], rD),
             'KS-max+D': (vals['KS-max'] / c['K'], rD)}
    res = {'Dmax': (rD0 > 1, rD0, 'D')}
    for m, (r1, r2) in parts.items():
        res[m] = (max(r1, r2) > 1, max(r1, r2), 'D' if r2 >= r1 else 'first')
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
        sc = Scorer(R, seed + 17000)
        dp = DPair(R, seed + 29000, CFG['chunk_n'])
        selected = set(map(tuple, sc.pairs.tolist()))
        for i, case in enumerate(cases):
            if part == 'A':
                X, truth, changed, strength = current_part_a(rng, CFG['chunk_n'], d, case, sc.pairs)
            else:
                X, truth, strength = current_part_b(rng, CFG['chunk_n'], d, ref_kind, case); changed = []
            vals, infos = rs.all_scores(sc, X)
            z = dp.z(X); vals['Dmax'] = float(z.max())
            truthset = set(map(tuple, truth))
            base = dict(part=part, reference=ref_kind, d=d, rep=rep, seed=seed, chunk=i, case=case, strength=strength,
                        n_true_pairs=len(truth), target_monitored=(int((9, 10) in selected) if part == 'B' else np.nan),
                        coverage=(len(truthset & selected) / len(truthset) if truth else np.nan))
            d_rank = [tuple(dp.pairs[j]) for j in np.argsort(-z, kind='stable')]
            lh_rank = [tuple(sc.pairs[j]) for j in np.argsort(-infos['LHRD']['pair'], kind='stable')]
            for m in METHODS:                                     # original methods, frozen cutoffs
                alarm = vals[m] > h[str(d)][m]
                row = dict(base, method=m, score=vals[m], detected=int(alarm))
                if m in PAIR_METHODS and truth:
                    rk = lh_rank if m == 'LHRD' else [tuple(sc.pairs[j]) for j in np.argsort(-infos[m]['pair'], kind='stable')]
                    top = int(rk[0] in truthset); row.update(pair_top1=top, joint_top1=int(alarm) * top)
                rows.append(row)
            for m, (alarm, score, dom) in combined(vals, cut[str(d)]).items():
                row = dict(base, method=m, score=score, detected=int(alarm), dominant=dom)
                if truth:
                    if dom == 'D':
                        top = int(d_rank[0] in truthset)
                    elif m == 'LHRD+D':
                        top = int(lh_rank[0] in truthset)
                    else:
                        top = 0                                   # marginal part: no pair ranking
                    row.update(pair_top1=top, joint_top1=int(alarm) * top)
                rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def run_parallel(fn, jobs, n_jobs, label):
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % max(1, len(futs) // 5) == 0 or i == len(futs):
                print(f'  [{label}] {i}/{len(futs)} jobs, {(time.time() - t0) / 60:.1f} min', flush=True)
    return rows


def batches(n):
    return [list(range(i, min(i + 5, n))) for i in range(0, n, 5)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--quick', action='store_true', help='10 test references per dimension (calibration unchanged)')
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    files = ['core.py', 'pyscores.py', 'hoeffding.py', 'extension_cases.py', 'run_extension.py', 'run_go_no_go.py',
             'PROTOCOL_go_no_go.md']
    (W / 'protocol.json').write_text(json.dumps(dict(CFG, backend=BACKEND, quick=a.quick,
        sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in files}), indent=1))
    print(f'backend {BACKEND}; {a.jobs} processes', flush=True)

    jobs = [(st, d, b) for st in ['calibration', 'validation'] for d in CFG['dims'] for b in batches(CFG[st]['refs'])]
    null = pd.DataFrame(run_parallel(null_job, jobs, a.jobs, 'calibration+validation'))
    null.to_csv(W / 'null_raw.csv', index=False)
    cut = cutoffs_from(null[null.stage == 'calibration'])
    (W / 'cutoffs.json').write_text(json.dumps(cut, indent=1))
    h = frozen_thresholds()

    nA = 10 if a.quick else CFG['test_a']['refs']
    nB = 10 if a.quick else CFG['test_b']['refs']
    jobs = [('A', 'gauss', d, b, h, cut) for d in CFG['dims'] for b in batches(nA)]
    jobs += [('B', k, d, b, h, cut) for k in PART_B for d in CFG['dims'] for b in batches(nB)]
    test = pd.DataFrame(run_parallel(test_job, jobs, a.jobs, 'test'))
    name = 'test_raw_quick.csv' if a.quick else 'test_raw.csv'
    test.to_csv(W / name, index=False)
    print('done ->', W / name, flush=True)


if __name__ == '__main__':
    main()
