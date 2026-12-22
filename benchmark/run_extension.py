"""Extension of the pair experiment: further nonlinear dependences, shape changes and mixed cases.

Requested by P. Porwik (Nov 2026): test whether LHRD's advantage on the X-shaped dependence also
holds for U-shaped and periodic dependences and for a change of shape of a dependence, and
whether LHRD still finds the changed pair when another feature changes at the same time.

The protocol below was fixed before any extension data were generated. Nothing is tuned:
  * the detectors, statistics, pair selection and the Scorer are the original study's (core.py);
  * the alarm cutoffs are the original study's frozen cutoffs, recomputed from its recorded
    calibration scores (numerical_results/synthetic_calibration_raw.csv, empirical_cut, 0.01);
  * new seeds are disjoint from every seed of the original study.

Part A (Gaussian references, as in the original study): the original 12 cases are repeated as a
paired anchor, plus 20 new cases. Part B: references that already contain a nonlinear dependence in
the noise pair (9, 10), which then weakens, vanishes or changes shape. Part B also generates null
chunks, because the frozen cutoffs were calibrated on references without such a pair.

Run (Spyder: open this file and press Run; or from a terminal):
    python run_extension.py            # all parts, all cores but one
    python run_extension.py --quick    # 10 references per dimension, for a first look
Results: work_extension/extension_raw.csv; then run analyze_extension.py.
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

from core import Scorer, synthetic_cov, synthetic_current, SYNCASES, METHODS, PAIR_METHODS, BACKEND  # noqa: E402
import run_study as rs  # noqa: E402
from extension_cases import nonlinear_y, shape_pair  # noqa: E402

W = HERE / 'work_extension'

APPEAR = [f'nl-{k}-{m}' for k in ['u', 'cos2', 'cos3', 'sin1'] for m in ['monitored', 'unmonitored']]
SWEEP = [f'nl-{k}-monitored-c{c}' for k in ['x', 'u', 'cos2'] for c in ['0.6', '0.8']]
SHAPE = ['shape-mixture', 'shape-clayton']
MIXED = ['mixed-scale', 'mixed-incident', 'mixed-two-shift', 'mixed-nonlinear']
PART_A = SYNCASES + APPEAR + SWEEP + SHAPE + MIXED
PART_B = {'u': ['null'] * 10 + ['u-weaken', 'u-vanish', 'u-to-x', 'u-to-cos2'],
          'cos2': ['null'] * 10 + ['cos2-weaken', 'cos2-vanish', 'cos2-to-u']}

PROTOCOL = dict(
    version='lhrd-pair-extension-2026-11-22-v1',
    base_study='core-pairs-2026-11-19-v1 (P. Porwik); core.py, Scorer and pair selection unchanged',
    dimensions=[20, 40, 80], ref_n=300, chunk_n=100, references_per_dimension=160,
    thresholds='frozen original synthetic cutoffs: empirical_cut(original calibration scores, 0.01)',
    seed_part_a=1720000, seed_part_b={'u': 1920000, 'cos2': 2020000},
    part_a_cases=PART_A, part_b_cases=PART_B,
    strength_default=0.95, strength_sweep=[0.6, 0.8],
    part_b_target_pair=[9, 10], part_b_reference_strength=0.95, part_b_weakened_strength=0.6,
    primary_endpoints=['detection probability per method at the frozen cutoffs',
                       'joint detection and correct top pair: LHRD raw views, LHRD excess, '
                       'Pearson-max, Spearman-max, Pair-Energy',
                       'Part B: null alarm rate per method; results also conditional on the '
                       'target pair being monitored'],
    marginals='every alternative keeps both marginals of the changed pair exactly N(0,1) '
              '(except the marginal changes of the mixed cases)',
)


def frozen_thresholds():
    cal = pd.read_csv(HERE / 'numerical_results' / 'synthetic_calibration_raw.csv')
    return {str(d): {m: rs.empirical_cut(cal[(cal.d == d) & (cal.method == m)].score, rs.CFG['synthetic_target_rate'])
                     for m in METHODS} for d in PROTOCOL['dimensions']}


def noise_target(d, pairs, monitored):
    """Same rule as the original study: first noise pair (indices >= 9) that is (not) monitored."""
    selected = set(map(tuple, pairs.tolist()))
    cand = [(i, j) for i in range(9, d) for j in range(i + 1, d) if ((i, j) in selected) == monitored]
    if not cand:
        raise ValueError('No eligible noise pair')
    return cand[0]


def gaussian(rng, n, S):
    return rng.standard_normal((n, S.shape[0])) @ np.linalg.cholesky(S).T


def current_part_a(rng, n, d, case, pairs):
    """Returns X, dependence targets, marginally changed features, strength."""
    if case in SYNCASES:
        X, truth, changed = synthetic_current(rng, n, d, case, pairs)
        return X, truth, changed, (0.95 if case.startswith('nonlinear') else np.nan)
    S = synthetic_cov(d)
    if case.startswith('nl-'):
        parts = case.split('-')
        kind, mon = parts[1], parts[2] == 'monitored'
        c = float(parts[3][1:]) if len(parts) > 3 else 0.95
        i, j = noise_target(d, pairs, mon)
        X = gaussian(rng, n, S)
        X[:, j] = nonlinear_y(rng, X[:, i], kind, c)
        return X, [(i, j)], [], c
    if case.startswith('shape-'):
        X = gaussian(rng, n, S)
        X[:, 3], X[:, 4] = shape_pair(rng, n, case.split('-')[1])
        return X, [(3, 4)], [], np.nan
    if case == 'mixed-nonlinear':
        i, j = noise_target(d, pairs, True)
        X = gaussian(rng, n, S)
        X[:, j] = nonlinear_y(rng, X[:, i], 'u', 0.95)
        X[:, 0] += 0.75
        return X, [(i, j)], [0], 0.95
    if case.startswith('mixed-'):
        S[0, 1] = S[1, 0] = 0.0
        X = gaussian(rng, n, S)
        if case == 'mixed-scale':
            X[:, 9] *= 1.7; changed = [9]
        elif case == 'mixed-incident':
            X[:, 2] += 0.75; changed = [2]
        elif case == 'mixed-two-shift':
            X[:, [9, 10]] += 0.75; changed = [9, 10]
        else:
            raise ValueError(case)
        return X, [(0, 1)], changed, np.nan
    raise ValueError(case)


def part_b_sample(rng, n, d, rel, strength):
    """Gaussian background with pair (9, 10) carrying relation `rel` (None = independent)."""
    X = gaussian(rng, n, synthetic_cov(d))
    if rel is not None:
        X[:, 10] = nonlinear_y(rng, X[:, 9], rel, strength)
    return X


def current_part_b(rng, n, d, ref_kind, case):
    if case == 'null':
        return part_b_sample(rng, n, d, ref_kind, 0.95), [], 0.95
    kind, change = case.split('-', 1)
    if change == 'weaken':
        return part_b_sample(rng, n, d, kind, 0.6), [(9, 10)], 0.6
    if change == 'vanish':
        return part_b_sample(rng, n, d, None, 0.0), [(9, 10)], 0.0
    new = change.split('-')[1]
    return part_b_sample(rng, n, d, new, 0.95), [(9, 10)], 0.95


def score_rows(scorer, X, truth, changed, h, base):
    vals, infos = rs.all_scores(scorer, X)
    truthset = set(map(tuple, truth))
    selected = set(map(tuple, scorer.pairs.tolist()))
    rows = []
    for m in METHODS:
        alarm = vals[m] > h[m]
        row = dict(base, method=m, score=vals[m], detected=int(alarm), n_true_pairs=len(truth),
                   truth_json=json.dumps([list(map(int, t)) for t in truth]), marginal_json=json.dumps(changed),
                   coverage=(len(truthset & selected) / len(truthset) if truth else np.nan))
        if m in PAIR_METHODS and truth:
            info = infos[m]
            order = np.argsort(-info['pair'], kind='stable')
            ranked = [tuple(scorer.pairs[j]) for j in order]
            k = len(truth); hits = sum(p in truthset for p in ranked[:k]); top = int(ranked[0] in truthset)
            row.update(top5_json=json.dumps([[int(a), int(b)] for a, b in ranked[:5]]), pair_top1=top,
                       pair_recall_k=hits / k, joint_top1=int(alarm) * top, conditional_top1=float(top) if alarm else np.nan)
            if m == 'LHRD':
                ex = info['excess']
                ex_pairs = [tuple(scorer.pairs[j]) for j in np.argsort(-ex, kind='stable')]
                ex_top = int(ex_pairs[0] in truthset) if ex.max() > 0 else 0
                row.update(excess_top1=ex_top, joint_excess_top1=int(alarm) * ex_top, pair_dominant=int(info['flag']))
        rows.append(row)
    return rows


def job(part, ref_kind, d, reps, h):
    out = W / 'checkpoints' / f'{part}_{ref_kind}_d{d}_r{reps[0]}-{reps[-1]}.json'
    if out.exists():
        return json.loads(out.read_text())
    n_ref, n_cur = PROTOCOL['ref_n'], PROTOCOL['chunk_n']
    rows = []
    for rep in reps:
        if part == 'A':
            seed = PROTOCOL['seed_part_a'] + rep
            rng = np.random.default_rng(seed)
            R = gaussian(rng, n_ref, synthetic_cov(d))
            cases = PART_A
        else:
            seed = PROTOCOL['seed_part_b'][ref_kind] + rep
            rng = np.random.default_rng(seed)
            R = part_b_sample(rng, n_ref, d, ref_kind, 0.95)
            cases = PART_B[ref_kind]
        scorer = Scorer(R, seed + 17000)
        for i, case in enumerate(cases):
            if part == 'A':
                X, truth, changed, c = current_part_a(rng, n_cur, d, case, scorer.pairs)
            else:
                X, truth, c = current_part_b(rng, n_cur, d, ref_kind, case)
                changed = []
            base = dict(part=part, reference=ref_kind, d=d, rep=rep, seed=seed, chunk=i, case=case, strength=c,
                        target_monitored=(int((9, 10) in set(map(tuple, scorer.pairs.tolist()))) if part == 'B' else np.nan))
            rows += score_rows(scorer, X, truth, changed, h[str(d)], base)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='10 references per dimension')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    n_refs = 10 if a.quick else PROTOCOL['references_per_dimension']
    prot = dict(PROTOCOL, references_used=n_refs, backend=BACKEND,
                code_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16]
                             for f in ['core.py', 'pyscores.py', 'extension_cases.py', 'run_extension.py']})
    (W / 'protocol.json').write_text(json.dumps(prot, indent=1))
    h = frozen_thresholds()
    (W / 'frozen_thresholds.json').write_text(json.dumps(h, indent=1))
    batches = [list(range(i, min(i + 5, n_refs))) for i in range(0, n_refs, 5)]
    jobs = [('A', 'gauss', d, b) for d in PROTOCOL['dimensions'] for b in batches]
    jobs += [('B', k, d, b) for k in PART_B for d in PROTOCOL['dimensions'] for b in batches]
    print(f'{len(jobs)} jobs on {a.jobs} processes; backend {BACKEND}', flush=True)
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, *j, h) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % max(1, len(futs) // 10) == 0 or i == len(futs):
                print(f'  {i}/{len(futs)} jobs, {(time.time() - t0) / 60:.1f} min', flush=True)
    name = 'extension_raw_quick.csv' if a.quick else 'extension_raw.csv'
    pd.DataFrame(rows).to_csv(W / name, index=False)
    print('done in %.1f min ->' % ((time.time() - t0) / 60), W / name, flush=True)


if __name__ == '__main__':
    main()
