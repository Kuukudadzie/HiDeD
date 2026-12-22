"""Comparison at matched false-alarm rates: LHRD, Chatterjee-only and LHRD-Dep.

Why: in the original runs every detector was calibrated to the same target (0.5 false alarms per 100 monitored
chunks), but the realised (validated) rates differed, e.g. 0.60 and 0.72 for Chatterjee-only against 0.55 and 0.51
for LHRD-Dep. F1 values at different false-alarm rates are not directly comparable. Here each method is set to the
same realised rate on separate stationary data, the rate is checked on fresh stationary data, and only then are
the test streams scored. Nothing is tuned on the test streams.

Design (for each regime = 'hidden' or 'standard', each of the five pools and each method):
  1. matching set:   100 new stationary streams (120 chunks). For each target rate f in LEVELS (false alarms per
                     100 monitored chunks) the alarm threshold is found by a grid search followed by bisection, so
                     that the realised rate on the matching set is as close to f as possible.
  2. fresh validation: 100 further new stationary streams; the realised rate at the chosen thresholds is reported.
  3. test:           the original test streams (same scenarios and seeds as the paper: 900 hidden, 6600 standard),
                     scored at every level with the chosen thresholds.

Methods (all from one lazily computed cache per stream, with the reference seeds of the original runs; a combination
scores max_k T_k / q_k with q_k the pilot quantile of part k at its share of 0.01, as in the paper):
  L+xi, L+S+xi, L+D+xi, L+xi+H   simpler combinations, to test whether every part of LHRD-Dep(5) is needed
Fixed-reference sensitivity (fixedref_raw.csv): for every test stream and method, the AUC of the base-reference scores of
the 8 chunks after the first drift onset against all chunks before it (no threshold, no reference renewal).

  LHRD             T_L                                       (= the LHRD comparator of the paper)
  Chatterjee-only  T_xi                                      (= the Chatterjee-only comparator of the supplementary run)
  LHRD-Dep         max_k T_k / q_k, k in {L, S, D, xi}       (q_k: the pilot quantiles of the paper, unchanged)
  LHRD-Dep5        max_k T_k / q_k, k in {L, S, D, xi, H}    (q_k: pilot quantiles from dep5.py; run dep5.py first)
Alarms renew the reference from the next three chunks, exactly as in the paper.

Run: python matched_fa.py [--jobs N]          -> work_matched/
Seeds (not used by any earlier experiment): standard 2010000 (matching) / 2020000 (validation),
hidden 2110000 (matching) / 2120000 (validation); test seeds as in the paper.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))

import run_study as rs  # noqa: E402
import stream_dep as sd  # noqa: E402
import hidden_streams as hs  # noqa: E402
from driftbench.inject import Scenario, preset  # noqa: E402
from run_go_no_go import DPair  # noqa: E402
from run_go_no_go_2 import XiPair  # noqa: E402
import dep5  # noqa: E402

QUICK = os.environ.get('MATCHED_QUICK') == '1'      # set by --quick before the worker processes start
W = HERE / ('work_matched_quick' if QUICK else 'work_matched')
DATASETS = rs.CFG['source_datasets']
SHARES = {'LHRD': {'L': 1.0}, 'Chatterjee-only': {'X': 1.0},
          'L+xi': {'L': .5, 'X': .5}, 'L+S+xi': {'L': .4, 'S': .3, 'X': .3}, 'L+D+xi': {'L': .4, 'D': .3, 'X': .3},
          'L+xi+H': {'L': .4, 'X': .3, 'H': .3},
          'LHRD-Dep': dep5.VARIANTS['LHRD-Dep4'], 'LHRD-Dep5': dep5.VARIANTS['LHRD-Dep5']}
METHODS = list(SHARES)
PILOT_PARTS = ['L', 'S', 'D', 'X', 'H']
LEVELS = [0.25, 0.5, 0.75, 1.0]          # false alarms per 100 monitored chunks; 0.5 is the paper's target
MCFG = dict(levels=LEVELS, methods=METHODS, n_matching=10 if QUICK else 100, n_validation=10 if QUICK else 100, chunks=120, bisection_rounds=6,
            seeds=dict(standard=dict(matching=2010000, validation=2020000, test=rs.CFG['stream_test_seed']),
                       hidden=dict(matching=2110000, validation=2120000, test=hs.HCFG['test_seed'])),
            grid_quantiles=[.97, .98, .985, .99, .9925, .995, .996, .997, .998, .999, .9995], post_window=8)


class LazyCache(dep5.LazyCache):
    """dep5.LazyCache (same references and seeds as the paper; parts computed on demand) with the method scores."""

    def score(self, key, t, method, q):
        sh = SHARES[method]
        if len(sh) == 1:                                   # single part: its raw score (as in the paper)
            return self.part(key, t, next(iter(sh)))
        return max(self.part(key, t, k) / q[method][k] for k in sh)


def replay(cache, method, thr, q):
    t, key, alarms, monitored = 0, (-1, 0), [], 0
    while t < len(cache.chunks):
        monitored += 1
        if cache.score(key, t, method, q) > thr:
            alarms.append(t); key = (t, key[1] + 1); t += 4
        else:
            t += 1
    return dict(alarms=alarms, features={}, monitored=monitored, warm=len(cache.chunks) - monitored)


def make_stream(regime, ds, scenario, seed):
    if regime == 'hidden':
        return hs.decoupled_stream(ds, scenario, seed)[0]
    return rs.poolstream(ds, scenario, seed)


def cache_of(st):
    return LazyCache(st.X_ref, np.array([x for x, _ in st.chunks]), st.seed)


def pilot_q(regime, ds):
    """Part cutoffs q_k of every combination, from the pilot streams of the paper (same seeds, base reference, no
    renewal), at the part's share of the nominal 0.01 rate. For LHRD-Dep and LHRD-Dep5 these are exactly the cutoffs
    of the paper and of dep5.py."""
    seed0, nref, nch = dep5.REG[regime]['pilot']
    vals = {k: [] for k in PILOT_PARTS}
    for rep in range(nref):
        c = cache_of(make_stream(regime, ds, Scenario('none', 'none', n_chunks=nch), seed0 + rep))
        for t in range(len(c.chunks)):
            for k in PILOT_PARTS:
                vals[k].append(c.part((-1, 0), t, k))
    return {m: {k: float(np.quantile(vals[k], 1 - w * dep5.NOMINAL)) for k, w in sh.items()}
            for m, sh in SHARES.items() if len(sh) > 1}


def rate(caches, method, thr, q):
    a = m = 0
    for c in caches:
        r = replay(c, method, thr, q); a += len(r['alarms']); m += r['monitored']
    return 100.0 * a / m, a, m


# ------------------------------------------------------------------ stage 1: thresholds on the matching set
def match_job(regime, ds):
    def work():
        q = pilot_q(regime, ds); s0 = MCFG['seeds'][regime]['matching']
        caches = [cache_of(make_stream(regime, ds, Scenario('none', 'none', n_chunks=MCFG['chunks']), s0 + r))
                  for r in range(MCFG['n_matching'])]
        rows, chosen = [], {}
        for method in METHODS:
            base = [c.score((-1, 0), t, method, q) for c in caches for t in range(len(c.chunks))]
            evals = {}

            def ev(thr):
                thr = float(thr)
                if thr not in evals:
                    fa, a, m = rate(caches, method, thr, q); evals[thr] = fa
                    rows.append(dict(regime=regime, dataset=ds, method=method, threshold=thr, fa_per100=fa, n_alarms=a, monitored=m))
                return evals[thr]
            for h in np.unique(np.quantile(base, MCFG['grid_quantiles'])):
                ev(h)
            chosen[method] = {}
            for f in LEVELS:
                for _ in range(MCFG['bisection_rounds']):
                    ts = sorted(evals); above = [t for t in ts if evals[t] > f]; below = [t for t in ts if evals[t] <= f]
                    if above and below and max(above) < min(below):
                        ev((max(above) + min(below)) / 2)
                    elif not below:
                        ev(max(ts) + 0.25 * (max(ts) - min(ts) + 1e-9))
                    elif not above:
                        ev(min(ts) - 0.25 * (max(ts) - min(ts) + 1e-9))
                    else:
                        break
                best = sorted(evals, key=lambda t: (abs(evals[t] - f), -t))[0]
                chosen[method][str(f)] = dict(threshold=best, matching_fa=evals[best])
        return dict(regime=regime, dataset=ds, q=q, chosen=chosen, rows=rows)
    return sd.checkpoint_in(W, 'match_%s_%s' % (regime, ds), work)


# ------------------------------------------------------------------ stage 2: fresh validation
def validate_job(regime, ds, seeds, ch, q):
    def work():
        s0 = MCFG['seeds'][regime]['validation']; rows = []
        for rep in seeds:
            c = cache_of(make_stream(regime, ds, Scenario('none', 'none', n_chunks=MCFG['chunks']), s0 + rep))
            for method in METHODS:
                for f in LEVELS:
                    thr = ch[method][str(f)]['threshold']; r = replay(c, method, thr, q)
                    rows.append(dict(regime=regime, dataset=ds, rep=rep, seed=s0 + rep, method=method, level=f, threshold=thr,
                                     n_alarms=len(r['alarms']), monitored=r['monitored']))
        return rows
    return sd.checkpoint_in(W, 'validate_%s_%s_%d-%d' % (regime, ds, seeds[0], seeds[-1]), work)


# ------------------------------------------------------------------ stage 3: test streams of the paper
def scenario_list(regime):
    """The scenarios of the paper: 9 hidden; 66 standard (the virtual drifts of the 'full' preset, i.e. without the
    three label-only changes and the no-drift stream)."""
    if regime == 'hidden':
        return hs.scenarios()
    return [s for s in preset('full') if s.kind == 'virtual' and s.drift_type != 'none']


def auc(pre, post):
    pre, post = np.asarray(pre), np.asarray(post)
    if not len(pre) or not len(post):
        return np.nan
    return float(((post[:, None] > pre[None, :]).sum() + 0.5 * (post[:, None] == pre[None, :]).sum()) / (len(pre) * len(post)))


def test_job(regime, ds, i, seeds, ch, q):
    def work():
        sc = scenario_list(regime)[i]; s0 = MCFG['seeds'][regime]['test']; rows = []
        for rep in seeds:
            st = make_stream(regime, ds, sc, s0 + rep); c = cache_of(st)
            onset = min(e.t for e in st.events) if st.events else None
            for method in METHODS:                         # fixed-reference sensitivity: no threshold, no renewal
                if onset is None:
                    break
                sc_all = [c.score((-1, 0), t, method, q) for t in range(len(c.chunks))]
                rows.append(dict(table='fixedref', regime=regime, dataset=ds, rep=rep, scenario=sc.name,
                                 drift_type=sc.drift_type, action=sc.action, method=method, onset=onset,
                                 auc=auc(sc_all[:onset], sc_all[onset:onset + MCFG['post_window']])))
            for method in METHODS:
                for f in LEVELS:
                    thr = ch[method][str(f)]['threshold']; r = replay(c, method, thr, q)
                    base = dict(regime=regime, dataset=ds, rep=rep, seed=s0 + rep, scenario=sc.name, drift_type=sc.drift_type,
                                action=sc.action, method=method, level=f, threshold=thr, n_chunks=len(st.chunks))
                    row = sd.metric_row(base, st, r, tolerances=(4, 8))
                    rows.append(dict({k: v for k, v in row.items() if k != 'events_json'}, table='test'))
        return rows
    return sd.checkpoint_in(W, 'test_%s_%s_%d_%d-%d' % (regime, ds, i, seeds[0], seeds[-1]), work)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--regimes', default='hidden,standard')
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--test-seeds', type=int, default=None, help='fewer test seeds for a quick check')
    ap.add_argument('--quick', action='store_true', help='smoke test: 10 matching/validation streams, 2 test seeds, '
                                                         'output in work_matched_quick/ (not for the paper)')
    a = ap.parse_args(argv)
    if a.quick and not QUICK:   # restart in quick mode so that spawned workers (Windows) see the same setting
        os.environ['MATCHED_QUICK'] = '1'
        import subprocess
        sys.exit(subprocess.call([sys.executable, __file__] + (argv if argv is not None else sys.argv[1:])))
    if QUICK:
        a.test_seeds = a.test_seeds or 2
    regimes = a.regimes.split(','); dsets = a.datasets.split(',')
    W.mkdir(exist_ok=True)
    (W / 'config.json').write_text(json.dumps(MCFG, indent=1))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = sd.run(ex, [(match_job, (rg, ds)) for rg in regimes for ds in dsets], 'matching')
        ch = {(r['regime'], r['dataset']): r['chosen'] for r in res}
        qq = {(r['regime'], r['dataset']): r['q'] for r in res}
        pd.DataFrame([x for r in res for x in r['rows']]).to_csv(W / 'matching_raw.csv', index=False)
        (W / 'thresholds.json').write_text(json.dumps({'%s/%s' % k: dict(chosen=v, q=qq[k]) for k, v in ch.items()}, indent=1))
        jobs = [(validate_job, (rg, ds, ss, ch[(rg, ds)], qq[(rg, ds)])) for rg in regimes for ds in dsets
                for ss in rs.batches(MCFG['n_validation'], 10)]
        pd.DataFrame(sd.run(ex, jobs, 'validation')).to_csv(W / 'validation_raw.csv', index=False)
        nseed = a.test_seeds or rs.CFG['stream_test_seeds']
        jobs = [(test_job, (rg, ds, i, ss, ch[(rg, ds)], qq[(rg, ds)])) for rg in regimes for ds in dsets
                for i in range(len(scenario_list(rg))) for ss in rs.batches(nseed, 10)]
        out = pd.DataFrame(sd.run(ex, jobs, 'test'))
        out[out.table == 'test'].dropna(axis=1, how='all').to_csv(W / 'test_raw.csv', index=False)
        out[out.table == 'fixedref'].dropna(axis=1, how='all').to_csv(W / 'fixedref_raw.csv', index=False)
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
