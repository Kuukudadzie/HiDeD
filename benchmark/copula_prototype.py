"""Prototype: does a pairwise empirical-copula component (copula_pair.CPair) strengthen LHRD-Dep?

Uses the controlled benchmark of run_go_no_go_2.py. The chunks are regenerated with the same seeds, so the stored
scores of L, S, D and xi (work_go_no_go_2/null_raw.csv, map_raw.csv, test_raw.csv) apply to exactly the same data;
only the copula component C is computed here (a stored xi score is recomputed for one chunk per reference as a check).
New cases (all components computed): the reference has a U-shaped or cosine relation on pair (9, 10), and the chunk
has the mirrored relation (feature 10 negated: U -> inverted U, cosine -> inverted cosine). These changes keep the
marginals, Pearson's and Spearman's correlation, and (sample by sample) Chatterjee's xi and Hoeffding's D unchanged.

Run: python copula_prototype.py [--jobs N]  -> work_copula/ (null_C.csv, test_C.csv, new_cases.csv)
"""
import argparse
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

from core import Scorer, synthetic_cov  # noqa: E402
import run_go_no_go_2 as g2  # noqa: E402
from run_extension import PART_A, PART_B, current_part_a, current_part_b, part_b_sample, gaussian  # noqa: E402
from copula_pair import CPair, HPair  # noqa: E402

W = HERE / 'work_copula'
NEW = dict(seed={'u': 3120000, 'cos2': 3220000}, refs=160, cases={'u': ['u-to-invu'], 'cos2': ['cos2-to-invcos2']})
CSEED = 43000            # CPair split seed offset (seed + CSEED), distinct from the other components
HSEED = 47000            # HPair split seed offset


def ckpt(name, fn):
    out = W / 'checkpoints' / (name + '.json')
    if out.exists():
        return json.loads(out.read_text())
    rows = fn()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def null_job(stage, d, reps):
    def work():
        c = g2.CFG[stage]; rows = []
        for rep in reps:
            seed = c['seed'] + rep
            rng = np.random.default_rng(seed)
            R = gaussian(rng, g2.CFG['ref_n'], synthetic_cov(d))
            cp = CPair(R, seed + CSEED, g2.CFG['chunk_n']); hp = HPair(R, seed + HSEED, g2.CFG['chunk_n'])
            xp = g2.XiPair(R, seed + 31000, g2.CFG['chunk_n'])
            for k in range(c['chunks']):
                X = gaussian(rng, g2.CFG['chunk_n'], synthetic_cov(d))
                row = dict(stage=stage, d=d, rep=rep, chunk=k, C=float(cp.z(X).max()), H=float(hp.z(X).max()))
                if k == 0:
                    row['Ximax_check'] = float(xp.z(X).max())
                rows.append(row)
        return rows
    return ckpt('null_%s_d%d_r%d-%d' % (stage, d, reps[0], reps[-1]), work)


def test_job(part, ref_kind, d, reps):
    def work():
        rows = []
        for rep in reps:
            if part == 'A':
                seed = g2.CFG['test_a']['seed'] + rep
                rng = np.random.default_rng(seed)
                R = gaussian(rng, g2.CFG['ref_n'], synthetic_cov(d)); cases = PART_A
            else:
                seed = g2.CFG['test_b']['seed'][ref_kind] + rep
                rng = np.random.default_rng(seed)
                R = part_b_sample(rng, g2.CFG['ref_n'], d, ref_kind, 0.95); cases = PART_B[ref_kind]
            sc = Scorer(R, seed + 17000)
            cp = CPair(R, seed + CSEED, g2.CFG['chunk_n']); hp = HPair(R, seed + HSEED, g2.CFG['chunk_n'])
            xp = g2.XiPair(R, seed + 31000, g2.CFG['chunk_n'])
            for i, case in enumerate(cases):
                if part == 'A':
                    X, truth, changed, strength = current_part_a(rng, g2.CFG['chunk_n'], d, case, sc.pairs)
                else:
                    X, truth, strength = current_part_b(rng, g2.CFG['chunk_n'], d, ref_kind, case)
                z = cp.z(X); top = tuple(int(v) for v in cp.pairs[int(np.argmax(z))])
                zh = hp.z(X); toph = tuple(int(v) for v in hp.pairs[int(np.argmax(zh))])
                row = dict(part=part, reference=ref_kind, d=d, rep=rep, chunk=i, case=case, C=float(z.max()),
                           C_top1=int(top in set(map(tuple, truth))) if truth else np.nan, H=float(zh.max()),
                           H_top1=int(toph in set(map(tuple, truth))) if truth else np.nan)
                if i == len(cases) - 1:
                    row['Ximax_check'] = float(xp.z(X).max())
                rows.append(row)
        return rows
    return ckpt('test_%s_%s_d%d_r%d-%d' % (part, ref_kind, d, reps[0], reps[-1]), work)


def new_job(kind, d, reps):
    def work():
        rows = []
        for rep in reps:
            seed = NEW['seed'][kind] + rep
            rng = np.random.default_rng(seed)
            R = part_b_sample(rng, g2.CFG['ref_n'], d, kind, 0.95)
            sc, dp, xp = g2.setup(R, seed)
            cp = CPair(R, seed + CSEED, g2.CFG['chunk_n']); hp = HPair(R, seed + HSEED, g2.CFG['chunk_n'])
            for i, case in enumerate(NEW['cases'][kind]):
                X = part_b_sample(rng, g2.CFG['chunk_n'], d, kind, 0.95)
                X[:, 10] = -X[:, 10]                                   # mirrored relation on pair (9, 10)
                v, _ = sc.compute(X, 'rank'); sp, _ = sc.compute(X, 'Spearman-max'); ks, _ = sc.compute(X, 'KS-max')
                zc = cp.z(X); zd = dp.z(X); zx = xp.z(X); zh = hp.z(X)
                top = lambda pairs, z: int(tuple(int(t) for t in pairs[int(np.argmax(z))]) == (9, 10))
                rows.append(dict(part='N', reference=kind, d=d, rep=rep, chunk=i, case=case,
                                 L=float(v['LHRD']), S=float(sp['Spearman-max']), K=float(ks['KS-max']),
                                 D=float(zd.max()), X=float(zx.max()), C=float(zc.max()), H=float(zh.max()),
                                 C_top1=top(cp.pairs, zc), H_top1=top(hp.pairs, zh), D_top1=top(dp.pairs, zd), X_top1=top(xp.pairs, zx),
                                 target_monitored=int((9, 10) in set(map(tuple, sc.pairs.tolist())))))
        return rows
    return ckpt('new_%s_d%d_r%d-%d' % (kind, d, reps[0], reps[-1]), work)


def run(jobs, n_jobs, label):
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = [ex.submit(fn, *a) for fn, a in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % max(1, len(futs) // 10) == 0 or i == len(futs):
                print('  [%s] %d/%d jobs, %.1f min' % (label, i, len(futs), (time.time() - t0) / 60), flush=True)
    return rows


def batches(n, size=10):
    return [list(range(i, min(i + size, n))) for i in range(0, n, size)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    dims = g2.CFG['dims']
    jobs = [(null_job, (st, d, b)) for st in ['calibration', 'validation'] for d in dims for b in batches(g2.CFG[st]['refs'])]
    pd.DataFrame(run(jobs, a.jobs, 'null')).to_csv(W / 'null_C.csv', index=False)
    jobs = [(new_job, (k, d, b)) for k in NEW['cases'] for d in dims for b in batches(NEW['refs'])]
    pd.DataFrame(run(jobs, a.jobs, 'new cases')).to_csv(W / 'new_cases.csv', index=False)
    jobs = [(test_job, ('A', 'gauss', d, b)) for d in dims for b in batches(g2.CFG['test_a']['refs'])]
    jobs += [(test_job, ('B', k, d, b)) for k in PART_B for d in dims for b in batches(g2.CFG['test_b']['refs'])]
    pd.DataFrame(run(jobs, a.jobs, 'test')).to_csv(W / 'test_C.csv', index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
