"""Real-data stream experiments for the proposed detector (LHRD-Dep) in Prof. Porwik's stream framework.

LHRD-Dep = LHRD + Spearman-max + D-max + xi-max (all pairs), combined by a weighted Bonferroni split of the
false-alarm budget (shares 0.4 / 0.2 / 0.2 / 0.2, as in the synthetic experiments). Each part is divided by its
null quantile at its share (estimated on the pilot streams of the original study, no reference renewal); the
combined score is the largest ratio, and its threshold is calibrated to the stream target rate (0.005 alarms
per monitored chunk) with exactly the calibration procedure of the original study (run_study.caltable /
choose / refine, same calibration and validation seeds, same three-chunk reference renewal).

Stages (resumable; output in work_streams/):
  calibrate   pilot -> part quantiles -> threshold grid -> 3 calibration rounds -> threshold per dataset
  validate    stationary validation streams (false-alarm rate)
  test        the scenarios of the original study ('full' preset), 20 seeds x 5 datasets

Run: python stream_dep.py [--jobs N] [--stage all|validate|test]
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
from scipy import stats

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))

import run_study as rs  # noqa: E402
from core import Scorer, Cache, replay, METHODS  # noqa: E402
from driftbench.inject import Scenario, preset, DriftEvent, Stream, _intensity  # noqa: E402
from driftbench.datasets import load_pool  # noqa: E402
from driftbench.metrics import evaluate  # noqa: E402
from run_go_no_go import DPair  # noqa: E402
from run_go_no_go_2 import XiPair  # noqa: E402

W = HERE / 'work_streams'
DATASETS = rs.CFG['source_datasets']
SCFG = dict(shares=dict(L=0.4, S=0.2, D=0.2, X=0.2), nominal=0.01, target=rs.CFG['stream_target_rate'], chunk_n=100)
NAME = 'LHRD-Dep'
PARTS = ['L', 'S', 'D', 'X']


# ------------------------------------------------------------------ scoring with reference renewal
class DepCache(Cache):
    """Cache of the part scores of every chunk, with the same reference-renewal keys as core.Cache."""

    def __init__(self, R, chunks, seed):
        super().__init__(R, chunks, seed)
        self.dep = {}
        self.parts = {}

    def depref(self, key):
        if key not in self.dep:
            t, g = key
            R = self.R if g == 0 else self.chunks[t + 1:t + 4].reshape(-1, self.R.shape[1])
            s = self.seed + 17000 + g * 1009
            self.dep[key] = (DPair(R, s + 12000, SCFG['chunk_n']), XiPair(R, s + 14000, SCFG['chunk_n']))
        return self.dep[key]

    def part_scores(self, key, t):
        k = (key, t)
        if k not in self.parts:
            X = self.chunks[t]
            sc = self.ref(key)
            v, info = sc.compute(X, 'rank')
            sp, spi = sc.compute(X, 'Spearman-max')
            dp, xp = self.depref(key)
            zd, zx = dp.z(X), xp.z(X)
            self.parts[k] = dict(L=v['LHRD'], S=sp['Spearman-max'], D=float(zd.max()), X=float(zx.max()),
                                 feat_L=np.asarray(info['features'], float),
                                 pairs_S=sc.pairs, z_S=np.asarray(spi['pair'], float),
                                 pairs_all=dp.pairs, z_D=zd, z_X=zx)
        return self.parts[k]


def combined(p, q):
    ratios = {k: p[k] / q[k] for k in PARTS}
    dom = max(ratios, key=ratios.get)
    return ratios[dom], dom


def feature_scores(p, dom, d):
    """Per-feature localisation vector of the dominant part."""
    if dom == 'L':
        return p['feat_L']
    pairs, z = (p['pairs_S'], p['z_S']) if dom == 'S' else (p['pairs_all'], p['z_D'] if dom == 'D' else p['z_X'])
    f = np.zeros(d)
    for (a, b), v in zip(pairs, z):
        f[a] = max(f[a], v); f[b] = max(f[b], v)
    return f


def replay_dep(cache, lam, q, localize=False):
    t = 0; key = (-1, 0); a = []; features = {}; dominant = {}; monitored = 0
    d = cache.R.shape[1]
    while t < len(cache.chunks):
        p = cache.part_scores(key, t); monitored += 1
        score, dom = combined(p, q)
        if score > lam:
            a.append(t); dominant[t] = dom
            if localize:
                features[t] = feature_scores(p, dom, d)
            key = (t, key[1] + 1); t += 4
        else:
            t += 1
    return dict(alarms=a, features=features, dominant=dominant, monitored=monitored, warm=len(cache.chunks) - monitored)


def _relation(rng, u, kind, c):
    """Normal score of a partner whose copula with u is X, U or cosine; the partner's marginal is uniform."""
    x = stats.norm.ppf(u)
    if kind == 'xdep':
        y0 = np.where(rng.random(len(u)) < .5, 1., -1.) * x
    elif kind == 'udep':
        y0 = stats.norm.ppf(np.abs(2 * u - 1))
    elif kind == 'cosdep':
        y0 = stats.norm.ppf(np.abs(2 * np.mod(2 * u, 1) - 1))
    else:
        raise ValueError(kind)
    y0 = np.clip(y0, -8, 8)
    return c * y0 + np.sqrt(1 - c * c) * rng.standard_normal(len(u))


# ------------------------------------------------------------------ helpers
def checkpoint_in(folder, name, fn):
    path = Path(folder) / 'checkpoints' / (name + '.json')
    if path.exists():
        return json.loads(path.read_text())
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(out)); tmp.replace(path)
    return out


def checkpoint(name, fn):
    return checkpoint_in(W, name, fn)


def stream_cache(st):
    return DepCache(st.X_ref, np.array([x for x, _ in st.chunks]), st.seed)


def metric_row(base, st, result, tolerances=(4, 8, 12)):
    row = dict(base, monitored=result['monitored'], warm=result['warm'], n_alarms=len(result['alarms']),
               alarms_json=json.dumps(result['alarms']),
               events_json=json.dumps([dict(t=e.t, features=e.features, label=e.label) for e in st.events]))
    for tol in tolerances:
        qq = evaluate(st.events, result['alarms'], result['features'], len(st.chunks), tol)
        for k, v in qq.items():
            row[k + ('' if tol == 4 else '_tol%d' % tol)] = float(v)
    return row


def _refine(table):
    target = SCFG['target']; a = table.sort_values('threshold'); lo = a[a.rate > target]; hi = a[a.rate <= target]
    if len(lo) and len(hi):
        return (float(lo.iloc[-1].threshold) + float(hi.iloc[0].threshold)) / 2
    span = max(float(a.threshold.max() - a.threshold.min()), abs(float(a.threshold.max())), .001)
    return float(a.threshold.max()) + .2 * span if len(lo) else float(a.threshold.min()) - .2 * span


def _choose(table):
    a = table.assign(above=table.rate > SCFG['target']).sort_values(['loss', 'above', 'threshold'], ascending=[True, True, False])
    return float(a.iloc[0].threshold)


# ------------------------------------------------------------------ stage 1: calibration
def calibrate_job(ds):
    def work():
        sh = SCFG['shares']; a0 = SCFG['nominal']
        pilot = {k: [] for k in PARTS}
        for rep in range(rs.CFG['stream_pilot_refs']):
            st = rs.poolstream(ds, Scenario('none', 'none', n_chunks=rs.CFG['stream_pilot_chunks']), rs.CFG['stream_pilot_seed'] + rep)
            cache = stream_cache(st)
            for t in range(len(st.chunks)):
                p = cache.part_scores((-1, 0), t)
                for k in PARTS:
                    pilot[k].append(p[k])
        q = {k: float(np.quantile(pilot[k], 1 - sh[k] * a0)) for k in PARTS}
        comb = [max(pilot[k][i] / q[k] for k in PARTS) for i in range(len(pilot['L']))]
        grid = [float(h) for h in np.unique(np.quantile(comb, [.98, .99, .9925, .995, .9975, .999, .9995]))]
        caches = []
        for rep in range(rs.CFG['stream_calibration_seeds']):
            st = rs.poolstream(ds, Scenario('none', 'none', n_chunks=rs.CFG['stationary_chunks']), rs.CFG['stream_calibration_seed'] + rep)
            caches.append(stream_cache(st))
        rows = []
        for r in range(rs.CFG['calibration_refinements'] + 1):
            for h in grid:
                for rep, cache in enumerate(caches):
                    res = replay_dep(cache, h, q)
                    rows.append(dict(dataset=ds, method=NAME, threshold=h, round=r, rep=rep,
                                     n_alarms=len(res['alarms']), monitored=res['monitored']))
            table = rs.caltable(pd.DataFrame(rows))
            grid = [_refine(table)]
        lam = _choose(rs.caltable(pd.DataFrame(rows)))
        return dict(dataset=ds, q=q, lam=lam, rows=rows, pilot_n=len(comb))
    return checkpoint('calibrate_%s' % ds, work)


# ------------------------------------------------------------------ stage 2: validation
def validate_job(ds, seeds, cal):
    def work():
        rows = []
        for rep in seeds:
            seed = rs.CFG['stream_validation_seed'] + rep
            st = rs.poolstream(ds, Scenario('none', 'none', n_chunks=rs.CFG['stationary_chunks']), seed)
            res = replay_dep(stream_cache(st), cal['lam'], cal['q'])
            rows.append(dict(stage='validation', dataset=ds, rep=rep, seed=seed, method=NAME, threshold=cal['lam'],
                             n_alarms=len(res['alarms']), monitored=res['monitored'], any_alarm=int(bool(res['alarms']))))
        return rows
    return checkpoint('validate_%s_%d-%d' % (ds, seeds[0], seeds[-1]), work)


# ------------------------------------------------------------------ stage 3: original scenarios
def test_job(ds, i, seeds, cal):
    def work():
        sc = preset('full')[i]; rows = []
        for rep in seeds:
            seed = rs.CFG['stream_test_seed'] + rep
            st = rs.poolstream(ds, sc, seed)
            res = replay_dep(stream_cache(st), cal['lam'], cal['q'], localize=True)
            base = dict(stage='test', dataset=ds, rep=rep, seed=seed, scenario=sc.name, drift_type=sc.drift_type,
                        action=sc.action, kind=sc.kind, magnitude=sc.magnitude, k=sc.n_drifted_features, method=NAME,
                        threshold=cal['lam'], n_chunks=len(st.chunks), dominant_json=json.dumps(res['dominant']))
            rows.append(metric_row(base, st, res))
        return rows
    return checkpoint('test_%s_%d_%d-%d' % (ds, i, seeds[0], seeds[-1]), work)


def run(ex, jobs, label):
    futs = [ex.submit(f, *a) for f, a in jobs]; out = []; n = len(futs); t0 = time.time()
    for j, f in enumerate(as_completed(futs), 1):
        r = f.result()
        out.extend(r if isinstance(r, list) else [r])
        if j % max(1, n // 10) == 0 or j == n:
            print('%s %d/%d  %.0fs' % (label, j, n, time.time() - t0), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--stage', default='all')
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    (W / 'config.json').write_text(json.dumps(dict(SCFG, original=rs.CFG), indent=1, default=str))
    stg = a.stage
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        cals = run(ex, [(calibrate_job, (ds,)) for ds in DATASETS], 'calibration')
        cal = {c['dataset']: dict(q=c['q'], lam=c['lam']) for c in cals}
        (W / 'calibration.json').write_text(json.dumps(cal, indent=1))
        pd.DataFrame([r for c in cals for r in c['rows']]).to_csv(W / 'calibration_raw.csv', index=False)
        if stg in ('all', 'validate'):
            jobs = [(validate_job, (ds, ss, cal[ds])) for ds in DATASETS for ss in rs.batches(rs.CFG['stream_validation_seeds'], 10)]
            pd.DataFrame(run(ex, jobs, 'validation')).to_csv(W / 'validation_raw.csv', index=False)
        if stg in ('all', 'test'):
            jobs = [(test_job, (ds, i, ss, cal[ds])) for ds in DATASETS for i in range(len(preset('full')))
                    for ss in rs.batches(rs.CFG['stream_test_seeds'], 10)]
            pd.DataFrame(run(ex, jobs, 'test')).to_csv(W / 'test_raw.csv', index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
