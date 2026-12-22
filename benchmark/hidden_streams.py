"""Hidden dependence drift embedded in real-data streams (all detectors, calibrated from scratch).

Stream design (same as the original stream benchmark: pool sampling with replacement, 500 reference rows,
chunks of 100, drifts at chunks 20 and 40, abrupt / gradual / recurrent patterns):
  * two features a, b are chosen at random for each stream and are *decoupled* in every row of the stream
    (reference and chunks): each is resampled from its own empirical marginal, independently of the row.
    All other features keep the real joint distribution of the pool.
  * at a drift, in the affected rows b is re-drawn from its own marginal so that its copula with a becomes
    X-, U- or cosine-shaped (strength c = 0.95). Before and after the drift every marginal distribution and
    every pairwise rank correlation is the same (the rank correlation of (a, b) is zero in both); only the
    copula of (a, b) changes.
Because decoupling changes the null distribution slightly, every detector (the ten of the original study
and LHRD-Dep) is calibrated again on decoupled stationary streams with the procedure of the original study
(pilot quantile grid, three calibration rounds, target 0.005 alarms per monitored chunk) and validated on
independent stationary streams.

Run: python hidden_streams.py [--jobs N]   ->  work_hidden/
"""
import argparse
import json
import os
import sys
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
from core import Cache, replay, METHODS, InstrumentedHRDD  # noqa: E402
from driftbench.inject import Scenario, DriftEvent, Stream, _intensity  # noqa: E402
from driftbench.datasets import load_pool  # noqa: E402

W = HERE / 'work_hidden'
DATASETS = rs.CFG['source_datasets']
HCFG = dict(c=0.95, pilot_seed=1110000, pilot_refs=12, pilot_chunks=120, calibration_seed=1120000, calibration_seeds=40,
            stationary_chunks=120, validation_seed=1130000, validation_seeds=100, test_seed=1140000, test_seeds=20,
            actions=['xdep', 'udep', 'cosdep'], types=['abrupt', 'gradual', 'recurrent'], rounds=3,
            target=rs.CFG['stream_target_rate'], shares=sd.SCFG['shares'], nominal=sd.SCFG['nominal'])
ALL = METHODS + [sd.NAME]


def scenarios():
    """Abrupt and gradual: one drift at chunk 20 (a second injection of the same relation would change nothing, so
    it would be an event that cannot be detected). Recurrent: the relation appears at 20 and 40 and disappears
    8 chunks later each time, so all four events are real changes."""
    return [Scenario('%s-%s' % (dt, act), dt, 'virtual', act, 1.0, 2,
                     drift_points=(20, 40) if dt == 'recurrent' else (20,))
            for act in HCFG['actions'] for dt in HCFG['types']]


def decoupled_stream(ds, scn, seed):
    data, label = load_pool(ds)
    rng = np.random.default_rng(seed)
    feats = [f for f in data.columns if f != label]
    Xpool = data[feats].to_numpy(dtype=float); ypool = data[label].to_numpy().astype(int)
    N, d = Xpool.shape
    a, b = (int(v) for v in rng.choice(d, 2, replace=False))

    def draw(n):
        idx = rng.integers(0, N, size=n)
        X = Xpool[idx].copy()
        X[:, a] = Xpool[rng.integers(0, N, size=n), a]
        X[:, b] = Xpool[rng.integers(0, N, size=n), b]
        return X, ypool[idx].copy()

    X_ref, y_ref = draw(scn.n_ref_chunks * scn.chunk_size)
    sorted_a = np.sort(Xpool[:, a]); sorted_b = np.sort(Xpool[:, b])

    def ecdf_a(x):
        lo = np.searchsorted(sorted_a, x, 'left'); hi = np.searchsorted(sorted_a, x, 'right')
        return (lo + rng.random(len(x)) * (hi - lo) + .5) / (N + 1)

    events = []
    if scn.drift_type != 'none':
        for p in scn.drift_points:
            events.append(DriftEvent(p, [a, b], 'gradual' if scn.drift_type == 'gradual' else 'on'))
            if scn.drift_type == 'recurrent':
                events.append(DriftEvent(p + scn.recurrent_length, [a, b], 'off'))
        events.sort(key=lambda e: e.t)
    chunks = []
    for t in range(scn.n_chunks):
        X, y = draw(scn.chunk_size)
        if scn.drift_type != 'none':
            for p in scn.drift_points:
                inten = _intensity(scn, p, t)
                rows = rng.random(scn.chunk_size) < inten if inten > 0 else None
                if rows is not None and rows.any():
                    z = sd._relation(rng, ecdf_a(X[rows, a]), scn.action, HCFG['c'])
                    v = sd.stats.norm.cdf(z)
                    X[rows, b] = sorted_b[np.minimum((v * N).astype(int), N - 1)]
        chunks.append((X, y))
    return Stream(X_ref, y_ref, chunks, events, feats, scn, seed), (a, b)


def run_method(cache, m, h, q=None, localize=False):
    if m == sd.NAME:
        return sd.replay_dep(cache, h, q, localize=localize)
    return replay(cache, m, h, localize=localize)


def calibrate_job(ds):
    def work():
        sh = HCFG['shares']; a0 = HCFG['nominal']
        pilot = {m: [] for m in METHODS}; parts = {k: [] for k in sd.PARTS}
        for rep in range(HCFG['pilot_refs']):
            st, _ = decoupled_stream(ds, Scenario('none', 'none', n_chunks=HCFG['pilot_chunks']), HCFG['pilot_seed'] + rep)
            cache = sd.stream_cache(st)
            hrdd = InstrumentedHRDD(); hrdd.fit(st.X_ref, None, st.seed + 17000)
            for t, (X, _) in enumerate(st.chunks):
                vals, _ = rs.all_scores(cache.ref((-1, 0)), X)
                _, vals['HRDD'] = hrdd.step(X, 1.)
                for m in METHODS:
                    pilot[m].append(float(vals[m]))
                p = cache.part_scores((-1, 0), t)
                for k in sd.PARTS:
                    parts[k].append(p[k])
        qs = [.98, .99, .9925, .995, .9975, .999, .9995]
        grid = {m: [float(h) for h in np.unique(np.quantile(pilot[m], qs))] for m in METHODS}
        q = {k: float(np.quantile(parts[k], 1 - sh[k] * a0)) for k in sd.PARTS}
        comb = [max(parts[k][i] / q[k] for k in sd.PARTS) for i in range(len(parts['L']))]
        grid[sd.NAME] = [float(h) for h in np.unique(np.quantile(comb, qs))]
        caches = []
        for rep in range(HCFG['calibration_seeds']):
            st, _ = decoupled_stream(ds, Scenario('none', 'none', n_chunks=HCFG['stationary_chunks']), HCFG['calibration_seed'] + rep)
            caches.append(sd.stream_cache(st))
        rows = []
        for r in range(HCFG['rounds']):
            for m in ALL:
                for h in grid[m]:
                    for rep, cache in enumerate(caches):
                        res = run_method(cache, m, h, q)
                        rows.append(dict(dataset=ds, method=m, threshold=h, round=r, rep=rep,
                                         n_alarms=len(res['alarms']), monitored=res['monitored']))
            table = rs.caltable(pd.DataFrame(rows))
            grid = {m: [sd._refine(table[table.method == m])] for m in ALL}
        table = rs.caltable(pd.DataFrame(rows))
        th = {m: sd._choose(table[table.method == m]) for m in ALL}
        return dict(dataset=ds, thresholds=th, q=q, rows=rows)
    return sd.checkpoint_in(W, 'calibrate_%s' % ds, work)


def validate_job(ds, seeds, cal):
    def work():
        rows = []
        for rep in seeds:
            seed = HCFG['validation_seed'] + rep
            st, _ = decoupled_stream(ds, Scenario('none', 'none', n_chunks=HCFG['stationary_chunks']), seed)
            cache = sd.stream_cache(st)
            for m in ALL:
                res = run_method(cache, m, cal['thresholds'][m], cal['q'])
                rows.append(dict(dataset=ds, rep=rep, seed=seed, method=m, threshold=cal['thresholds'][m],
                                 n_alarms=len(res['alarms']), monitored=res['monitored']))
        return rows
    return sd.checkpoint_in(W, 'validate_%s_%d-%d' % (ds, seeds[0], seeds[-1]), work)


def test_job(ds, i, seeds, cal):
    def work():
        sc = scenarios()[i]; rows = []
        for rep in seeds:
            seed = HCFG['test_seed'] + rep
            st, pair = decoupled_stream(ds, sc, seed)
            cache = sd.stream_cache(st)
            base = dict(dataset=ds, rep=rep, seed=seed, scenario=sc.name, drift_type=sc.drift_type, action=sc.action,
                        kind='virtual', n_chunks=len(st.chunks), pair=json.dumps(pair))
            for m in ALL:
                res = run_method(cache, m, cal['thresholds'][m], cal['q'], localize=True)
                extra = dict(dominant_json=json.dumps(res.get('dominant', {})))
                rows.append(sd.metric_row(dict(base, method=m, threshold=cal['thresholds'][m], **extra), st, res))
        return rows
    return sd.checkpoint_in(W, 'test_%s_%d_%d-%d' % (ds, i, seeds[0], seeds[-1]), work)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--test-only', action='store_true', help='reuse calibration.json and validation_raw.csv')
    a = ap.parse_args(argv)
    W.mkdir(exist_ok=True)
    if a.test_only:
        cal = json.loads((W / 'calibration.json').read_text())
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            jobs = [(test_job, (ds, i, ss, cal[ds])) for ds in DATASETS for i in range(len(scenarios()))
                    for ss in rs.batches(HCFG['test_seeds'], 10)]
            pd.DataFrame(sd.run(ex, jobs, 'test')).to_csv(W / 'test_raw.csv', index=False)
        print('done', flush=True)
        return
    (W / 'config.json').write_text(json.dumps(HCFG, indent=1))
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        cals = sd.run(ex, [(calibrate_job, (ds,)) for ds in DATASETS], 'calibration')
        cal = {c['dataset']: dict(thresholds=c['thresholds'], q=c['q']) for c in cals}
        (W / 'calibration.json').write_text(json.dumps(cal, indent=1))
        pd.DataFrame([r for c in cals for r in c['rows']]).to_csv(W / 'calibration_raw.csv', index=False)
        jobs = [(validate_job, (ds, ss, cal[ds])) for ds in DATASETS for ss in rs.batches(HCFG['validation_seeds'], 10)]
        pd.DataFrame(sd.run(ex, jobs, 'validation')).to_csv(W / 'validation_raw.csv', index=False)
        jobs = [(test_job, (ds, i, ss, cal[ds])) for ds in DATASETS for i in range(len(scenarios()))
                for ss in rs.batches(HCFG['test_seeds'], 10)]
        pd.DataFrame(sd.run(ex, jobs, 'test')).to_csv(W / 'test_raw.csv', index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
