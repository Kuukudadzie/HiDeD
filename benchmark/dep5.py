"""LHRD-Dep with the copula cell-count component H (five parts), on the real-data streams of the paper.

LHRD-Dep5 = LHRD + Spearman-max + D-max + xi-max + H-max, weighted Bonferroni shares 0.40 / 0.15 / 0.15 / 0.15 / 0.15
(the 0.6 dependence share of the four-part method split equally over the four dependence parts; fixed in advance,
as in the controlled prototype copula_prototype.py). H is copula_pair.HPair: two-sample chi-square on a 4 x 4 grid of
within-sample rank cells for every pair, standardized like D and xi.

Everything else is exactly as for the four-part method of the paper, for both stream benchmarks:
  standard  rs.poolstream streams; pilot 710000 (12 x 120 chunks), calibration 720000 (40 x 120), validation 820000
            (100 x 120), test 920000 (20 seeds x all scenarios of the 'full' preset)            [stream_dep.py]
  hidden    decoupled streams with injected X/U/cosine relations; pilot 1110000, calibration 1120000,
            validation 1130000, test 1140000 (20 seeds x 9 scenarios)                         [hidden_streams.py]
Part cutoffs q_k are pilot quantiles at the part's share of the nominal 0.01 rate; the combined threshold is
calibrated to 0.005 alarms per monitored chunk with the same three-round procedure (rs.caltable, _refine, _choose);
alarms renew the reference from the next three chunks. The variant 'LHRD-Dep4' (four parts, shares of the paper)
reproduces the published LHRD-Dep exactly and is used as a check.

The ten comparison detectors are not rerun: their streams, seeds and calibrations are unchanged.

Run: python dep5.py [--jobs N] [--variants LHRD-Dep5] [--regimes hidden,standard] [--datasets ...]
     -> work_dep5/<regime>/{calibration.json, calibration_raw.csv, validation_raw.csv, test_raw.csv}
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
from copula_pair import HPair  # noqa: E402

W = HERE / 'work_dep5'
DATASETS = rs.CFG['source_datasets']
VARIANTS = {'LHRD-Dep4': dict(L=.4, S=.2, D=.2, X=.2),
            'LHRD-Dep5': dict(L=.4, S=.15, D=.15, X=.15, H=.15)}
NOMINAL = sd.SCFG['nominal']
TARGET = sd.SCFG['target']
QS = [.98, .99, .9925, .995, .9975, .999, .9995]
REG = dict(
    standard=dict(pilot=(rs.CFG['stream_pilot_seed'], rs.CFG['stream_pilot_refs'], rs.CFG['stream_pilot_chunks']),
                  calibration=(rs.CFG['stream_calibration_seed'], rs.CFG['stream_calibration_seeds'], rs.CFG['stationary_chunks']),
                  validation=(rs.CFG['stream_validation_seed'], rs.CFG['stream_validation_seeds'], rs.CFG['stationary_chunks']),
                  test=(rs.CFG['stream_test_seed'], rs.CFG['stream_test_seeds']), rounds=rs.CFG['calibration_refinements'] + 1),
    hidden=dict(pilot=(hs.HCFG['pilot_seed'], hs.HCFG['pilot_refs'], hs.HCFG['pilot_chunks']),
                calibration=(hs.HCFG['calibration_seed'], hs.HCFG['calibration_seeds'], hs.HCFG['stationary_chunks']),
                validation=(hs.HCFG['validation_seed'], hs.HCFG['validation_seeds'], hs.HCFG['stationary_chunks']),
                test=(hs.HCFG['test_seed'], hs.HCFG['test_seeds']), rounds=hs.HCFG['rounds']))


class LazyCache(sd.DepCache):
    """Per-part scores, computed only when needed, with the reference-renewal keys and seeds of the paper
    (D: seed+17000+1009g+12000, xi: +14000, H: +16000)."""

    def __init__(self, R, chunks, seed):
        super().__init__(R, chunks, seed)
        self.dp, self.xp, self.hp, self.val, self.vec = {}, {}, {}, {}, {}

    def _s(self, key):
        return self.seed + 17000 + key[1] * 1009

    def _R(self, key):
        t, g = key
        return self.R if g == 0 else self.chunks[t + 1:t + 4].reshape(-1, self.R.shape[1])

    def _obj(self, store, cls, key, off):
        if key not in store:
            store[key] = cls(self._R(key), self._s(key) + off, sd.SCFG['chunk_n'])
        return store[key]

    def part(self, key, t, k):
        kk = (key, t, k)
        if kk not in self.val:
            X = self.chunks[t]
            if k == 'L':
                v, info = self.ref(key).compute(X, 'rank')
                self.val[kk] = float(v['LHRD']); self.vec[kk] = np.asarray(info['features'], float)
            elif k == 'S':
                sc = self.ref(key); v, info = sc.compute(X, 'Spearman-max')
                self.val[kk] = float(v['Spearman-max']); self.vec[kk] = (sc.pairs, np.asarray(info['pair'], float))
            else:
                obj = {'D': (self.dp, DPair, 12000), 'X': (self.xp, XiPair, 14000), 'H': (self.hp, HPair, 16000)}[k]
                o = self._obj(*obj[:2], key, obj[2]); z = o.z(X)
                self.val[kk] = float(z.max()); self.vec[kk] = (o.pairs, z)
        return self.val[kk]

    def features(self, key, t, k, d):
        self.part(key, t, k); v = self.vec[(key, t, k)]
        if k == 'L':
            return v
        pairs, z = v; f = np.zeros(d)
        for (a, b), s in zip(pairs, z):
            f[a] = max(f[a], s); f[b] = max(f[b], s)
        return f


def combined(cache, key, t, shares, q):
    r = {k: cache.part(key, t, k) / q[k] for k in shares}
    dom = max(r, key=r.get)
    return r[dom], dom


def replay(cache, shares, q, lam, localize=False):
    t, key, alarms, feats, dom_at, monitored = 0, (-1, 0), [], {}, {}, 0
    d = cache.R.shape[1]
    while t < len(cache.chunks):
        monitored += 1
        s, dom = combined(cache, key, t, shares, q)
        if s > lam:
            alarms.append(t); dom_at[t] = dom
            if localize:
                feats[t] = cache.features(key, t, dom, d)
            key = (t, key[1] + 1); t += 4
        else:
            t += 1
    return dict(alarms=alarms, features=feats, dominant=dom_at, monitored=monitored, warm=len(cache.chunks) - monitored)


def make_stream(regime, ds, scenario, seed):
    return hs.decoupled_stream(ds, scenario, seed)[0] if regime == 'hidden' else rs.poolstream(ds, scenario, seed)


def cache_of(st):
    return LazyCache(st.X_ref, np.array([x for x, _ in st.chunks]), st.seed)


def stationary(regime, ds, stage, rep):
    seed0, _, n = REG[regime][stage]
    return cache_of(make_stream(regime, ds, Scenario('none', 'none', n_chunks=n), seed0 + rep))


def scenario_list(regime):
    return hs.scenarios() if regime == 'hidden' else preset('full')


def folder(regime):
    return W / regime


def calibrate_job(regime, ds, variant):
    def work():
        sh = VARIANTS[variant]; P = list(sh)
        _, npilot, _ = REG[regime]['pilot']
        pilot = {k: [] for k in P}
        for rep in range(npilot):
            c = stationary(regime, ds, 'pilot', rep)
            for t in range(len(c.chunks)):
                for k in P:
                    pilot[k].append(c.part((-1, 0), t, k))
        q = {k: float(np.quantile(pilot[k], 1 - sh[k] * NOMINAL)) for k in P}
        comb = [max(pilot[k][i] / q[k] for k in P) for i in range(len(pilot['L']))]
        grid = [float(h) for h in np.unique(np.quantile(comb, QS))]
        _, ncal, _ = REG[regime]['calibration']
        caches = [stationary(regime, ds, 'calibration', rep) for rep in range(ncal)]
        rows = []
        for r in range(REG[regime]['rounds']):
            for h in grid:
                for rep, c in enumerate(caches):
                    res = replay(c, sh, q, h)
                    rows.append(dict(dataset=ds, method=variant, threshold=h, round=r, rep=rep,
                                     n_alarms=len(res['alarms']), monitored=res['monitored']))
            grid = [sd._refine(rs.caltable(pd.DataFrame(rows)))]
        lam = sd._choose(rs.caltable(pd.DataFrame(rows)))
        return dict(regime=regime, dataset=ds, variant=variant, q=q, lam=lam, rows=rows)
    return sd.checkpoint_in(folder(regime), 'calibrate_%s_%s' % (variant, ds), work)


def validate_job(regime, ds, variant, seeds, cal):
    def work():
        rows = []
        for rep in seeds:
            c = stationary(regime, ds, 'validation', rep)
            res = replay(c, VARIANTS[variant], cal['q'], cal['lam'])
            dom = list(res['dominant'].values())
            rows.append(dict(regime=regime, dataset=ds, rep=rep, seed=REG[regime]['validation'][0] + rep, method=variant,
                             threshold=cal['lam'], n_alarms=len(res['alarms']), monitored=res['monitored'],
                             **{'alarms_by_' + k: dom.count(k) for k in VARIANTS[variant]}))
        return rows
    return sd.checkpoint_in(folder(regime), 'validate_%s_%s_%d-%d' % (variant, ds, seeds[0], seeds[-1]), work)


def test_job(regime, ds, variant, i, seeds, cal):
    def work():
        sc = scenario_list(regime)[i]; rows = []
        seed0 = REG[regime]['test'][0]
        for rep in seeds:
            st = make_stream(regime, ds, sc, seed0 + rep)
            res = replay(cache_of(st), VARIANTS[variant], cal['q'], cal['lam'], localize=True)
            base = dict(regime=regime, dataset=ds, rep=rep, seed=seed0 + rep, scenario=sc.name, drift_type=sc.drift_type,
                        action=sc.action, kind=sc.kind, method=variant, threshold=cal['lam'], n_chunks=len(st.chunks),
                        dominant_json=json.dumps({str(k): v for k, v in res['dominant'].items()}))
            row = sd.metric_row(base, st, res)
            rows.append({k: v for k, v in row.items() if k != 'events_json'})
        return rows
    return sd.checkpoint_in(folder(regime), 'test_%s_%s_%d_%d-%d' % (variant, ds, i, seeds[0], seeds[-1]), work)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--variants', default='LHRD-Dep5')
    ap.add_argument('--regimes', default='hidden,standard')
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--calibrate-only', action='store_true')
    a = ap.parse_args(argv)
    variants, regimes, dsets = a.variants.split(','), a.regimes.split(','), a.datasets.split(',')
    t0 = time.time()
    for rg in regimes:
        folder(rg).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        cals = sd.run(ex, [(calibrate_job, (rg, ds, v)) for rg in regimes for ds in dsets for v in variants], 'calibration')
        cal = {}
        for c in cals:
            cal.setdefault(c['regime'], {}).setdefault(c['variant'], {})[c['dataset']] = dict(q=c['q'], lam=c['lam'])
        for rg in regimes:
            (folder(rg) / 'calibration.json').write_text(json.dumps(cal[rg], indent=1))
            pd.DataFrame([r for c in cals if c['regime'] == rg for r in c['rows']]).to_csv(folder(rg) / 'calibration_raw.csv', index=False)
        if a.calibrate_only:
            return
        for rg in regimes:
            nval = REG[rg]['validation'][1]; ntest = REG[rg]['test'][1]
            jobs = [(validate_job, (rg, ds, v, ss, cal[rg][v][ds])) for v in variants for ds in dsets for ss in rs.batches(nval, 10)]
            pd.DataFrame(sd.run(ex, jobs, 'validation ' + rg)).to_csv(folder(rg) / 'validation_raw.csv', index=False)
            jobs = [(test_job, (rg, ds, v, i, ss, cal[rg][v][ds])) for v in variants for ds in dsets
                    for i in range(len(scenario_list(rg))) for ss in rs.batches(ntest, 10)]
            pd.DataFrame(sd.run(ex, jobs, 'test ' + rg)).to_csv(folder(rg) / 'test_raw.csv', index=False)
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
