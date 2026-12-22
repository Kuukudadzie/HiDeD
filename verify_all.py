"""Recompute the results of the ICCS paper from the files in this repository and compare (Python 3.8+).

    python verify_all.py                    # benchmark, motion (from the stored windows), mobility, 31-subset study
    python verify_all.py --quick            # skip the benchmark tables (about 30 s saved)
    python verify_all.py --dsads data/DSADS_UCI.zip   # also redo the pair screening and window extraction from raw DSADS

Every script runs on a temporary copy, so nothing in the repository is changed.
Checks:
  1. the regenerated files equal the stored ones (numbers to 1e-9, per-window motion statistics recomputed from the
     raw archive to 1e-6; text columns exactly);
  2. each value printed in the paper (written into the checks below) follows from the regenerated files after rounding;
     the mobility study and the walking record are supplementary analyses that the ICCS version does not include.
Mobility needs mobility/taxi.csv (python data/fetch_data.py taxi); without it that part is skipped and reported.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
ENV.pop('PYTHONSAFEPATH', None)          # the scripts import modules that sit next to them
TOL = 1e-9
FAIL = []


def report(ok, msg):
    print(('  ok    ' if ok else '  FAIL  ') + msg)
    if not ok:
        FAIL.append(msg)


def run(script, cwd, args=()):
    r = subprocess.run([sys.executable, script] + [str(a) for a in args], cwd=str(cwd), env=ENV,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit('%s failed in %s' % (script, cwd))
    return r.stdout


def same_csv(stored, new, label, tol=TOL):
    a, b = pd.read_csv(stored), pd.read_csv(new)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return report(False, '%s: shape or columns differ' % label)
    worst = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            d = (a[c] - b[c]).abs()
            both_nan = a[c].isna() & b[c].isna()
            if (d.isna() & ~both_nan).any():
                return report(False, '%s: missing values differ in %s' % (label, c))
            worst = max(worst, float(d[~both_nan].max() if (~both_nan).any() else 0.0))
        elif not (a[c].fillna('<NA>').astype(str) == b[c].fillna('<NA>').astype(str)).all():
            return report(False, '%s: text differs in column %s' % (label, c))
    report(worst <= tol, '%s (largest difference %.1e)' % (label, worst))


def check_value(name, paper, computed, decimals):
    """paper value as printed; computed value rounded half-up to the printed number of decimals."""
    r = math.floor(computed * 10 ** decimals + 0.5) / 10 ** decimals
    report(abs(r - paper) < 1e-12, '%-58s paper %s  computed %.5f' % (name, paper, computed))


def copy(folder, tmp):
    dst = Path(tmp) / folder
    shutil.copytree(str(ROOT / folder), str(dst), ignore=shutil.ignore_patterns('__pycache__'))
    return dst


# ---------------------------------------------------------------- 1. controlled benchmark and streams
def benchmark(tmp):
    print('\n[1] Tables 1-2, stream results, coverage and cost (benchmark/make_tables_v5.py)')
    b = copy('benchmark', tmp)
    run('make_tables_v5.py', b, [b / 'out'])
    pat = r'\\newcommand\{\\n(\w+)\}\{(.*)\}'
    new = dict(re.findall(pat, (b / 'out' / 'numbers_v5.tex').read_text()))
    ref = dict(re.findall(pat, (ROOT / 'benchmark' / 'reference' / 'numbers_v5.tex').read_text()))
    bad = [k for k in ref if new.get(k) != ref[k]]
    report(not bad and len(new) == len(ref), '%d in-text numbers equal reference/numbers_v5.tex%s'
           % (len(ref), '' if not bad else ' (differ: %s)' % bad[:10]))
    for sub in ('tables', 'supp'):
        for f in sorted((ROOT / 'benchmark' / 'reference' / sub).glob('*.tex')):
            report(f.read_text() == (b / 'out' / sub / f.name).read_text(), 'table %s/%s identical' % (sub, f.name))
    for f in ('tests_v5.csv', 'matched_summary.csv'):
        same_csv(ROOT / 'benchmark' / 'reference' / f, b / 'out' / f, 'benchmark/reference/' + f)


# ---------------------------------------------------------------- 2. motion sensors (DSADS)
def motion(tmp, dsads):
    print('\n[2] Motion recordings, Table 3 and Fig. 3 (motion/)')
    if dsads:
        # pair screening and window extraction from the raw recordings, checked against the stored windows
        x = Path(tmp) / 'motion_raw'
        shutil.copytree(str(ROOT / 'motion'), str(x), ignore=shutil.ignore_patterns('__pycache__'))
        run('screen.py', x, [Path(dsads).resolve()])
        run('measure.py', x, [Path(dsads).resolve()])
        for n in ('U1', 'U2', 'X1', 'X2'):
            a, b = np.load(str(ROOT / 'motion' / (n + '.npy'))), np.load(str(x / (n + '.npy')))
            report(a.shape == b.shape and np.allclose(a, b, atol=TOL, rtol=0),
                   'motion/%s.npy re-extracted from the raw archive (largest difference %.1e)'
                   % (n, float(np.abs(a - b).max()) if a.shape == b.shape else float('nan')))
            # per-window statistics of every method; BLAS and library versions change the last digits
            same_csv(ROOT / 'motion' / (n + '.csv'), x / (n + '.csv'), 'motion/%s.csv statistics recomputed' % n, tol=1e-6)
    m = copy('motion', tmp)          # the detector runs on the stored windows
    run('within.py', m)
    for f in ('results.csv', 'shape.csv', 'within.csv', 'within_windows.csv'):
        same_csv(ROOT / 'motion' / f, m / f, 'motion/' + f)
    res = pd.read_csv(m / 'results.csv')
    res = res[res.case == 'U1'].set_index(['mode', 'method'])
    table3 = {'KS': (.996, .490), 'Pearson': (.590, .593), 'Spearman': (.554, .593), 'MMD': (.993, .822),
              'Energy': (.972, .961), 'xi': (.918, .945), 'H': (.961, .929), 'LHRD-Dep': (.877, .976)}
    for meth, (raw, rank) in table3.items():
        check_value('Table 3 %s, original' % meth, raw, res.loc[('raw', meth), 'meanAUC'], 3)
        check_value('Table 3 %s, within-window ranks' % meth, rank, res.loc[('rank', meth), 'meanAUC'], 3)
    row = res.loc[('rank', 'LHRD-Dep')]
    for p, v in zip((5, 6, 7, 8), (.986, .971, .956, .991)):
        check_value('HiDeD ranked AUC, participant %d' % p, v, row['AUC%d' % p], 3)
    report(row.TP == 201 and row.FP == 26, 'HiDeD flags 201/228 cross-trainer and 26/228 stepper windows')
    sh = pd.read_csv(m / 'shape.csv')
    sh = sh[sh.case == 'U1'].set_index(['person', 'activity'])['U']
    for p, st, ct in zip((5, 6, 7, 8), (.44, .44, .29, .12), (.70, .77, .69, .89)):
        check_value('Q_U stepper, participant %d' % p, st, sh[(p, 13)], 2)
        check_value('Q_U cross trainer, participant %d' % p, ct, sh[(p, 14)], 2)
    inc = [sh[(p, 14)] - sh[(p, 13)] for p in (5, 6, 7, 8)]
    check_value('Q_U increase, smallest', .26, min(inc), 2)
    check_value('Q_U increase, largest', .77, max(inc), 2)
    check_value('Q_U increase, mean', .44, float(np.mean(inc)), 2)
    w = pd.read_csv(m / 'within.csv').set_index(['person', 'mode', 'method'])['AUC']
    report(all(w[(p, 'raw', k)] == 1.0 for p in (7, 8) for k in ('Spearman', 'LHRD-Dep')),
           'walking halves (supplementary): Spearman and HiDeD AUC = 1 for participants 7 and 8')


# ---------------------------------------------------------------- 3. mobility (bike sharing, NYC taxi)
def mobility(tmp):
    print('\n[3] Mobility records (supplementary study, not in the ICCS version; mobility/)')
    if not (ROOT / 'mobility' / 'taxi.csv').exists():
        print('  SKIPPED: mobility/taxi.csv is missing. Run: python data/fetch_data.py taxi')
        return
    m = copy('mobility', tmp)
    log = run('study.py', m)
    run('paired.py', m)
    for f in ('results.csv', 'daily.csv', 'paired.csv'):
        same_csv(ROOT / 'mobility' / f, m / f, 'mobility/' + f)
    # results.csv stores AUCs rounded to 4 decimals; recompute them unrounded from the daily scores
    dl = pd.read_csv(m / 'daily.csv')
    dl = dl[dl.split == 'test']
    wd = pd.to_datetime(dl.date).dt.dayofweek          # Thursday 3, Friday 4, Saturday 5, Sunday 6
    auc = {}
    for s_ in dl.series.unique():
        for meth in ('MMD', 'Energy', 'H', 'LHRD-Dep'):
            pos = dl.loc[(dl.series == s_) & (wd >= 5), meth].values
            neg = dl.loc[(dl.series == s_) & wd.isin([3, 4]), meth].values
            d = pos[:, None] - neg[None, :]
            auc[(s_, meth)] = float(((d > 0) + 0.5 * (d == 0)).mean())
    r = pd.Series(auc)
    stored = pd.read_csv(m / 'results.csv').set_index(['series', 'method'])['AUC']
    report(all(abs(round(v, 4) - stored[k]) < 1e-12 for k, v in auc.items()), 'unrounded AUCs agree with results.csv')
    table4 = {'Taxi': (.787, .789, .952, .904), 'Registered': (.851, .897, .977, .944),
              'Casual': (.849, .858, .765, .829), 'Total': (.736, .847, .982, .950),
              'Casual-Registered': (.916, .916, .842, .970)}
    for s, vals in table4.items():
        for meth, v in zip(('MMD', 'Energy', 'H', 'LHRD-Dep'), vals):
            check_value('earlier-draft Table 4 %s, %s' % (s, meth), v, r[(s, meth)], 3)
    for meth, v in (('LHRD-Dep', .919), ('H', .903), ('Energy', .862), ('MMD', .828)):
        check_value('mean AUC over the five profiles, %s' % meth, v, float(r.xs(meth, level=1).mean()), 3)
    pr = pd.read_csv(m / 'paired.csv').set_index(['series', 'method'])
    for meth, v in (('LHRD-Dep', 80), ('MMD', 21), ('Energy', 26), ('H', 92)):
        t = pr.loc[('Total', meth)]
        report(t.TP_at_common_FP == v and t.FP == 7, 'total rentals, 7 control alarms: %s finds %d of 94 weekend days' % (meth, v))
    shares = [list(map(float, re.findall(r'[\d.]+', ln.split('[', 1)[1]))) for ln in log.splitlines()
              if ln.startswith(('Mon-Wed', 'Sat-Sun'))]
    # profiles are printed for Taxi, Registered, Casual, Total (in that order): rows 6 and 7 are Total Mon-Wed, Sat-Sun
    check_value('second-harmonic share, total rentals, Mon-Wed (%)', 33.6, 100 * shares[6][1], 1)
    check_value('second-harmonic share, total rentals, Sat-Sun (%)', 6.0, 100 * shares[7][1], 1)


# ---------------------------------------------------------------- 4. 31-subset simulation
def ablation(tmp):
    print('\n[4] 31 component subsets (ablation/multi/analysis.py)')
    a = copy('ablation', tmp)
    run('multi/analysis.py', a)
    run('multi/show.py', a)          # writes position.csv and comparison.png
    for f in ('cases.csv', 'ranking.csv', 'position.csv'):
        same_csv(ROOT / 'ablation' / 'multi' / f, a / 'multi' / f, 'ablation/multi/' + f)
    rk = pd.read_csv(a / 'multi' / 'ranking.csv')
    rk = rk[(rk.split == 'test') & (rk.alpha == 0.01) & (rk['mode'] == 'fixed')].set_index('config')['macroF1']
    check_value('window score without S (L+D+xi+H)', .5887, rk['L+D+xi+H'], 4)
    check_value('window score, all five components', .5880, rk['L+S+D+xi+H'], 4)
    keys = ['L', 'S', 'D', 'xi', 'H']
    names = ['+'.join(keys[i] for i in range(5) if k >> i & 1) for k in range(1, 32)]
    u = np.load(str(a / 'multi' / 'test_boot.npy'))
    d = u[:, names.index('L+D+xi+H')] - u[:, names.index('L+S+D+xi+H')]
    check_value('paired difference', .00064, rk['L+D+xi+H'] - rk['L+S+D+xi+H'], 5)
    lo, hi = np.quantile(d, [.025, .975])
    check_value('95% interval, lower', -.00192, lo, 5)
    check_value('95% interval, upper', .00278, hi, 5)
    c = pd.read_csv(a / 'multi' / 'cases.csv')
    c = c[(c.split == 'test') & (c.alpha == 0.01) & (c['mode'] == 'fixed')]
    rec = c.groupby(['config', 'case'])['recall'].mean()
    check_value('new selected correlation, all five', .665, rec[('L+S+D+xi+H', 'linear_m')], 3)
    check_value('new selected correlation, without S', .472, rec[('L+D+xi+H', 'linear_m')], 3)
    check_value('new unselected correlation, all five', .600, rec[('L+S+D+xi+H', 'linear_u')], 3)
    check_value('new unselected correlation, without D', .077, rec[('L+S+xi+H', 'linear_u')], 3)
    report(rec[('L+S+D+xi+H', 'lossP2_m')] == 1 and rec[('L+S+D+xi+H', 'lossP2_u')] == 1, 'P2 disappearance detected in every comparison')
    check_value('P2 -> P3 replacement detected (%)', 1.3, 100 * rec[('L+S+D+xi+H', 'replaceP2_m')], 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='skip the benchmark tables')
    ap.add_argument('--dsads', help='path to the raw DSADS archive (data/fetch_data.py dsads)')
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from unpack_data import unpack
    unpack(verbose=False)                # stored raw results are kept as zip files
    dsads = args.dsads or (str(ROOT / 'data' / 'DSADS_UCI.zip') if (ROOT / 'data' / 'DSADS_UCI.zip').exists() else None)
    with tempfile.TemporaryDirectory() as tmp:
        if not args.quick:
            benchmark(tmp)
        motion(tmp, dsads)
        mobility(tmp)
        ablation(tmp)
    print('\n%s' % ('ALL CHECKS PASSED' if not FAIL else '%d CHECK(S) FAILED:\n  ' % len(FAIL) + '\n  '.join(FAIL)))
    sys.exit(1 if FAIL else 0)
