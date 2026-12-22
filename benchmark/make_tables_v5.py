"""Tables, figures and in-text numbers of draft v5 (five-part LHRD-Dep), generated from raw results only.

Inputs (all produced by RUN_ME_iccs.py, RUN_ME_matched.py and RUN_ME_v5.py)
  controlled benchmark  work_go_no_go_2/{test_raw,null_raw,map_raw}.csv, numerical_results/synthetic_validation_raw.csv,
                        work_copula/{null_C,test_C,new_cases}.csv  (component scores, re-evaluated via copula_eval.py)
  real-data streams     numerical_results/stream_{test,validation}_raw.csv, work_hidden/*, work_xi/*  (comparators)
                        work_dep5/{standard,hidden}/*                                              (five-part LHRD-Dep)
  matched false alarms  work_matched/{test_raw,validation_raw,fixedref_raw,pearson_check_summary}.csv
  other                 work_go_no_go_2/cost.csv, work_dep5/tie_permutation.csv, work_extension/mechanism_effects.csv
Run:  python make_tables_v5.py [output folder]          (default: paper_v5)
Outputs: tables/*.tex, supp/*.tex, figures/*.pdf, numbers_v5.tex, tests_v5.csv
Statistics: 95% intervals from 5000 bootstrap resamples of the 20 seed indices (streams); paired sign-flip tests on
seed-level mean differences (49,999 flips) with Holm correction within each stated family.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / 'paper_v5'
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import analyze as an  # noqa: E402
import copula_eval as ce  # noqa: E402   (changes the working directory to HERE as well)

TAB, SUP, FIG = OUT / 'tables', OUT / 'supp', OUT / 'figures'
for p in (TAB, SUP, FIG):
    p.mkdir(parents=True, exist_ok=True)
RD = dict(keep_default_na=False, na_values=[''])
NUM, TESTS = {}, []
DEP, DEP4, XI = 'LHRD-Dep', 'LHRD-Dep4', 'Chatterjee-only'
ORIG = ['KS-max', 'MMD', 'Energy', 'HRDD', 'Pair-Energy', 'Pearson-max', 'Spearman-max', 'LHRD']
SHOW = ORIG + [XI, DEP]                      # the ten detectors of the main comparison
OTHERS = [m for m in SHOW if m != DEP]
LBL = dict((m, m) for m in SHOW)
LBL[DEP] = 'LHRD-Dep'
LBL[XI] = r'$\xi$-only'


def num(key, value, fmt='{:.2f}'):
    assert key.isalpha(), key
    assert key not in NUM, 'macro defined twice: ' + key
    NUM[key] = value if isinstance(value, str) else fmt.format(value)


def prel(p):
    return '<0.001' if p < 0.001 else '=%.3f' % p


def fmt_row(vals, fmt='{:.2f}', floor=0.10):
    """Bold rule used in every table: the largest rounded value is bold (all tied values), unless it is <= floor."""
    s = [fmt.format(v) if v is not None and np.isfinite(v) else '--' for v in vals]
    nums = [float(x) for x in s if x != '--']
    if not nums:
        return s
    top = max(nums)
    ok = floor is None or top > floor
    return [r'\textbf{' + x + '}' if ok and x != '--' and float(x) == top else x for x in s]


def write(folder, name, lines):
    (folder / name).write_text('\n'.join(lines) + '\n')


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        out[j] = min(1.0, run)
    return out


def signflip(d, seed, flips=49999):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    s = rng.choice([-1.0, 1.0], size=(flips, len(d)))
    return (1 + np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12)) / (flips + 1)


def paired_family(seedmeans, base, refs, family, seed):
    """seedmeans: rep x method; sign-flip test of base - ref per ref, Holm within the family."""
    rows = []
    for i, m in enumerate(refs):
        d = (seedmeans[base] - seedmeans[m]).values
        rows.append(dict(family=family, base=base, reference=m, diff=float(d.mean()), p=signflip(d, seed + i)))
    hp = holm([r['p'] for r in rows])
    for r, h in zip(rows, hp):
        r['p_holm'] = h
    TESTS.extend(rows)
    return pd.DataFrame(rows).set_index('reference')


# ======================================================================= controlled benchmark
t2 = pd.read_csv('work_go_no_go_2/test_raw.csv', **RD)
DETO = t2[t2.method.isin(ORIG)].pivot_table(index=['part', 'case'], columns='method', values='detected', aggfunc='mean')
val = pd.read_csv('numerical_results/synthetic_validation_raw.csv')
nullG = dict((m, val[val.method == m].detected.mean()) for m in ORIG if m != 'LHRD')
nullB = dict((m, DETO.loc[('B', 'null'), m]) for m in ORIG if m != 'LHRD')

# component-score variants: all cutoffs re-estimated on the same calibration null scores (copula_eval.py)
VAR = {'LHRD': {'L': 1.0}, XI: {'X': 1.0}, 'H-only': {'H': 1.0}, 'D-only': {'D': 1.0},
       'L+xi': {'L': .5, 'X': .5}, 'L+S+xi': {'L': .4, 'S': .3, 'X': .3}, 'L+D+xi': {'L': .4, 'D': .3, 'X': .3},
       'L+xi+H': {'L': .4, 'X': .3, 'H': .3}, DEP4: {'L': .4, 'S': .2, 'D': .2, 'X': .2},
       DEP: {'L': .4, 'S': .15, 'D': .15, 'X': .15, 'H': .15},
       'L+S+D+xi+C': {'L': .4, 'S': .15, 'D': .15, 'X': .15, 'C': .15}, 'C-only': {'C': 1.0}}
cnull, ct = ce.load()
VDET, VFA = {}, {}
for name, w in VAR.items():
    det, fa = ce.evaluate(cnull, ct, w)
    VDET[name] = pd.Series(det, index=ct.index).groupby([ct.part, ct.case]).mean()
    VFA[name] = (np.mean(list(fa.values())), VDET[name].loc[('B', 'null')])
VD = pd.DataFrame(VDET)
stored = ct.dropna(subset=['stored_dep'])
num('ReproDep', (pd.Series(ce.evaluate(cnull, ct, VAR[DEP4])[0], index=ct.index).loc[stored.index] == stored.stored_dep).mean(), '{:.4f}')
for m in ['LHRD', XI, DEP]:
    nullG[m], nullB[m] = VFA[m]


def det(part, case, m):
    if m in VD.columns:
        return VD.loc[(part, case), m] if (part, case) in VD.index else np.nan
    return DETO.loc[(part, case), m] if (part, case) in DETO.index else np.nan


MAR = ['marginal-one', 'marginal-shared', 'scale-one']
LIN = ['drop-one', 'reverse-one', 'drop-two-disjoint', 'drop-two-overlap', 'new-monitored']
UCM = ['nl-u-monitored', 'nl-cos2-monitored', 'nl-cos3-monitored']
UCU = ['nl-u-unmonitored', 'nl-cos2-unmonitored', 'nl-cos3-unmonitored']
WEAK = ['nl-x-monitored-c0.8', 'nl-u-monitored-c0.8', 'nl-cos2-monitored-c0.8', 'nl-x-monitored-c0.6',
        'nl-u-monitored-c0.6', 'nl-cos2-monitored-c0.6']
MIX = ['mixed', 'mixed-scale', 'mixed-incident', 'mixed-two-shift', 'mixed-nonlinear']
HID = ['nonlinear-monitored', 'nonlinear-unmonitored'] + UCM + UCU
CLASSES = [  # disjoint classes of the controlled benchmark: (label, part, cases)
    ('Shift/scale of features', 'A', MAR),
    ('Correlation change, monitored pairs', 'A', LIN),
    ('New correlation, unmonitored pair', 'A', ['new-unmonitored']),
    ('X-shape appears (m)', 'A', ['nonlinear-monitored']),
    ('X-shape appears (u)', 'A', ['nonlinear-unmonitored']),
    ('U/periodic appears (m)', 'A', UCM),
    ('U/periodic appears (u)', 'A', UCU),
    (r'Weaker hidden relation ($c=0.8,0.6$)', 'A', WEAK),
    ('Correlated sine relation appears', 'A', ['nl-sin1-monitored', 'nl-sin1-unmonitored']),
    ('Copula shape, same correlation', 'A', ['shape-mixture', 'shape-clayton']),
    ('Dependence and marginal change', 'A', MIX),
    ('Hidden relation weakens/vanishes', 'B', ['u-weaken', 'u-vanish', 'cos2-weaken', 'cos2-vanish']),
    ('Hidden relation replaced', 'B', ['u-to-x', 'u-to-cos2', 'cos2-to-u']),
    ('Hidden relation mirrored', 'N', ['u-to-invu', 'cos2-to-invcos2']),
]
PARTA = sorted(c for (p, c) in DETO.index if p == 'A')
PARTB7 = ['u-weaken', 'u-vanish', 'u-to-x', 'u-to-cos2', 'cos2-weaken', 'cos2-vanish', 'cos2-to-u']


def cls_mean(part, cases, m):
    v = [det(part, c, m) for c in cases]
    return np.nan if any(not np.isfinite(x) for x in v) else float(np.mean(v))


L = [r'\begin{tabular}{@{}l' + 'c' * len(SHOW) + '@{}}', r'\toprule',
     'Change (cases) & ' + ' & '.join(r'\rotatebox{70}{' + LBL[m] + '}' for m in SHOW) + r' \\', r'\midrule']
for lab, part, cases in CLASSES:
    L.append(lab + ' (%d) & ' % len(cases) + ' & '.join(fmt_row([cls_mean(part, cases, m) for m in SHOW])) + r' \\')
L.append(r'\midrule')
L.append(r'Mean, hidden relation appears (8) & ' + ' & '.join(fmt_row([cls_mean('A', HID, m) for m in SHOW])) + r' \\')
L.append(r'Mean, Part A (%d) & ' % len(PARTA) + ' & '.join(fmt_row([cls_mean('A', PARTA, m) for m in SHOW])) + r' \\')
L.append(r'Mean, Part B (7) & ' + ' & '.join(fmt_row([cls_mean('B', PARTB7, m) for m in SHOW])) + r' \\')
L.append(r'False alarms, Gaussian ref. & ' + ' & '.join('{:.3f}'.format(nullG[m]) for m in SHOW) + r' \\')
L.append(r'False alarms, nonlinear ref. & ' + ' & '.join('{:.3f}'.format(nullB[m]) for m in SHOW) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_controlled.tex', L)
num('NCases', str(len(PARTA) + 7 + 2))
num('NPartA', str(len(PARTA)))
num('CHidDep', cls_mean('A', HID, DEP)); num('CHidXi', cls_mean('A', HID, XI)); num('CHidL', cls_mean('A', HID, 'LHRD'))
num('CAllDep', cls_mean('A', PARTA, DEP)); num('CAllXi', cls_mean('A', PARTA, XI)); num('CAllL', cls_mean('A', PARTA, 'LHRD'))
num('CAllBestOther', max(cls_mean('A', PARTA, m) for m in OTHERS))
num('CBDep', cls_mean('B', PARTB7, DEP)); num('CBXi', cls_mean('B', PARTB7, XI))
num('CMirDep', cls_mean('N', ['u-to-invu', 'cos2-to-invcos2'], DEP))
num('CMirXi', cls_mean('N', ['u-to-invu', 'cos2-to-invcos2'], XI))
num('CMirDepFour', cls_mean('N', ['u-to-invu', 'cos2-to-invcos2'], DEP4))
num('CMirH', cls_mean('N', ['u-to-invu', 'cos2-to-invcos2'], 'H-only'))
num('CXmDep', det('A', 'nonlinear-monitored', DEP)); num('CXmL', det('A', 'nonlinear-monitored', 'LHRD'))
num('CXmXi', det('A', 'nonlinear-monitored', XI)); num('CXmDepFour', det('A', 'nonlinear-monitored', DEP4))
for m, k in [(DEP, 'Dep'), ('Pearson-max', 'P'), ('Spearman-max', 'S'), ('LHRD', 'L'), (XI, 'Xi')]:
    num('CLin' + k, cls_mean('A', LIN, m))
num('CShapeMax', max(cls_mean('A', ['shape-mixture', 'shape-clayton'], m) for m in SHOW))
for c, k in [('nl-u-monitored-c0.8', 'Ueight'), ('nl-cos2-monitored-c0.8', 'CosEight')]:
    num('C%sDep' % k, det('A', c, DEP)); num('C%sXi' % k, det('A', c, XI))
num('NullMin', min(min(nullG.values()), min(nullB.values())), '{:.3f}')
num('NullMax', max(max(nullG.values()), max(nullB.values())), '{:.3f}')
num('NullDep', nullG[DEP], '{:.3f}'); num('NullBDep', nullB[DEP], '{:.3f}')
# stored vs re-estimated LHRD cutoffs (consistency check, printed only)
print('controlled LHRD Part A: stored cutoffs %.3f, re-estimated %.3f' % (DETO.loc['A', 'LHRD'].mean(), cls_mean('A', PARTA, 'LHRD')))

# full per-case table (supplement)
SUPM = ORIG + [XI, DEP4, DEP]
L = [r'\begin{tabular}{@{}ll' + 'c' * len(SUPM) + '@{}}', r'\toprule',
     'Part & Case & ' + ' & '.join(r'\rotatebox{70}{' + LBL.get(m, m).replace(DEP4, r'LHRD-Dep without $H$') + '}' for m in SUPM) + r' \\',
     r'\midrule']
for lab, part, cases in CLASSES:
    for c in cases:
        L.append(part.replace('N', 'B') + ' & ' + c.replace('_', r'\_') + ' & ' + ' & '.join(fmt_row([det(part, c, m) for m in SUPM])) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_controlled_cases.tex', L)

# ======================================================================= component configurations (coverage table)
CONF = ['LHRD', XI, 'L+xi', 'L+S+xi', 'L+D+xi', 'L+xi+H', DEP4, DEP]
CLBL = {'LHRD': '$L$', XI: r'$\xi$', 'L+xi': r'$L\xi$', 'L+S+xi': r'$LS\xi$', 'L+D+xi': r'$LD\xi$',
        'L+xi+H': r'$L\xi H$', DEP4: r'$LSD\xi$', DEP: r'$LSD\xi H$'}
MAP_MATCHED = {'LHRD': 'LHRD', XI: 'Chatterjee-only', 'L+xi': 'L+xi', 'L+S+xi': 'L+S+xi', 'L+D+xi': 'L+D+xi',
               'L+xi+H': 'L+xi+H', DEP4: 'LHRD-Dep', DEP: 'LHRD-Dep5'}
mt = pd.read_csv('work_matched/test_raw.csv', **RD)
mt = mt[mt.table == 'test'] if 'table' in mt.columns else mt
mt['conf'] = mt.method.map(dict((v, k) for k, v in MAP_MATCHED.items()))
mv = pd.read_csv('work_matched/validation_raw.csv', **RD)
mv['conf'] = mv.method.map(dict((v, k) for k, v in MAP_MATCHED.items()))
assert mt.conf.notna().all() and mv.conf.notna().all()
REAL = [('standard', 'shift', 'Shift'), ('standard', 'scale', 'Scale'), ('standard', 'normal', 'Replaced by normal'),
        ('standard', 'corr', 'Correlation change'), ('hidden', 'udep', 'U-shape injected'),
        ('hidden', 'cosdep', 'Periodic injected'), ('hidden', 'xdep', 'X-shape injected')]
m05 = mt[mt.level == 0.5]
realF = pd.DataFrame(dict((lab, m05[(m05.regime == rg) & (m05.action == a)].groupby('conf').f1.mean())
                          for rg, a, lab in REAL)).T[CONF]
ctrlF = pd.DataFrame(dict((lab, pd.Series(dict((m, cls_mean(part, cases, m)) for m in CONF)))
                          for lab, part, cases in CLASSES)).T[CONF]
allF = pd.concat([ctrlF, realF])
num('NClasses', str(len(allF))); num('NCtrlClasses', str(len(ctrlF))); num('NRealClasses', str(len(realF)))


def shortfall(F):
    return (F.max(axis=1).values[:, None] - F.values).max(axis=0)


sh_all, sh_real, sh_ctrl = [pd.Series(shortfall(F), index=CONF) for F in (allF, realF, ctrlF)]
mean_all = allF.mean(axis=0)

# seed bootstrap of the real-data part (shortfall and mean over the seven real types)
rng = np.random.default_rng(5150)
lab_of = dict(((rg, a), lab) for rg, a, lab in REAL)
d05 = m05.assign(type=[lab_of[(r, a)] for r, a in zip(m05.regime, m05.action)])
S_ = d05.pivot_table(index='rep', columns=['type', 'conf'], values='f1', aggfunc='sum')
C_ = d05.pivot_table(index='rep', columns=['type', 'conf'], values='f1', aggfunc='count')
reps = S_.index.values
bsh, bmean = [], []
tl = [lab for _, _, lab in REAL]
for _ in range(5000):
    w = np.bincount(rng.integers(0, len(reps), len(reps)), minlength=len(reps))
    F = np.array([[(w @ S_[(t, m)].values) / (w @ C_[(t, m)].values) for m in CONF] for t in tl])
    bsh.append((F.max(1)[:, None] - F).max(0)); bmean.append(F.mean(0))
bsh, bmean = np.array(bsh), np.array(bmean)

L = [r'\begin{tabular}{@{}l' + 'c' * len(CONF) + '@{}}', r'\toprule',
     r'Drift class & ' + ' & '.join(CLBL[m] for m in CONF) + r' \\', r'\midrule',
     r'\multicolumn{%d}{@{}l}{\textit{Controlled benchmark: detection probability, false-alarm rate 0.01}} \\' % (len(CONF) + 1)]
for lab, row in ctrlF.iterrows():
    L.append(lab + ' & ' + ' & '.join(fmt_row(row.values)) + r' \\')
L.append(r'\addlinespace[2pt]\multicolumn{%d}{@{}l}{\textit{Real-data streams: F1 at 0.5 validated false alarms per 100 chunks}} \\' % (len(CONF) + 1))
for lab, row in realF.iterrows():
    L.append(lab + ' & ' + ' & '.join(fmt_row(row.values)) + r' \\')
L.append(r'\midrule')
L.append(r'Mean over all %d classes & ' % len(allF) + ' & '.join(fmt_row(mean_all.values)) + r' \\')
L.append(r'Largest shortfall, all classes & ' + ' & '.join('%.2f' % v for v in sh_all.values) + r' \\')
L.append(r'Largest shortfall, real streams & ' + ' & '.join('%.2f' % v for v in sh_real.values) + r' \\')
L.append(r'\quad 95\% seed-bootstrap interval & ' + ' & '.join(
    r'{\tiny %.2f--%.2f}' % (np.quantile(bsh[:, j], .025), np.quantile(bsh[:, j], .975)) for j in range(len(CONF))) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_coverage.tex', L)
KEY = {'LHRD': 'L', XI: 'Xi', 'L+xi': 'LXi', 'L+S+xi': 'LSXi', 'L+D+xi': 'LDXi', 'L+xi+H': 'LXiH', DEP4: 'DepFour', DEP: 'Dep'}
for j, m in enumerate(CONF):
    k = KEY[m]
    num('CovShortAll' + k, sh_all[m]); num('CovShortReal' + k, sh_real[m]); num('CovShortCtrl' + k, sh_ctrl[m])
    num('CovMeanAll' + k, mean_all[m])
    num('CovShortReal%sLo' % k, np.quantile(bsh[:, j], .025)); num('CovShortReal%sHi' % k, np.quantile(bsh[:, j], .975))
    num('CovWorstAll' + k, (allF.max(axis=1) - allF[m]).idxmax().replace('$', '').replace('\\', ''), '{}')
    for lab, kk in [('X-shape appears (m)', 'Xm'), ('Correlation change, monitored pairs', 'Lin'),
                    ('New correlation, unmonitored pair', 'NewU'), ('Hidden relation mirrored', 'Mir'),
                    ('Hidden relation replaced', 'Swap'), ('Shift/scale of features', 'Mar'),
                    ('U/periodic appears (u)', 'UCu')]:
        num('Cov%s%s' % (kk, k), ctrlF.loc[lab, m])
    for lab, kk in [('Shift', 'Shift'), ('Scale', 'Scale'), ('X-shape injected', 'XInj'), ('U-shape injected', 'UInj'),
                    ('Periodic injected', 'CosInj'), ('Correlation change', 'Corr'), ('Replaced by normal', 'Repl')]:
        num('Cov%s%s' % (kk, k), realF.loc[lab, m])

# ======================================================================= matched false-alarm comparison
fa_m = mv.groupby(['regime', 'conf', 'level']).apply(lambda d: 100 * d.n_alarms.sum() / d.monitored.sum()).rename('fa')
f1_m = mt.groupby(['regime', 'conf', 'level']).f1.mean().rename('f1')
summ = pd.concat([fa_m, f1_m], axis=1).reset_index()
summ.to_csv(OUT / 'matched_summary.csv', index=False)
pm = {}
for rg in ['hidden', 'standard']:
    for lev in sorted(mt.level.unique()):
        sm = mt[(mt.regime == rg) & (mt.level == lev)].groupby(['rep', 'conf']).f1.mean().unstack('conf')
        pm[(rg, lev)] = paired_family(sm, DEP, [m for m in CONF if m != DEP], 'matched-%s-%.2f' % (rg, lev),
                                      seed=7000 + int(lev * 100) + (0 if rg == 'hidden' else 50))
    sm = mt[(mt.regime == rg) & (mt.level == 0.5)].groupby(['rep', 'conf']).f1.mean().unstack('conf')
    paired_family(sm, 'L+xi+H', [DEP], 'matched-%s-0.50-light' % rg, seed=7900 + (0 if rg == 'hidden' else 1))


def stars(p):
    return '' if p >= 0.05 else ('$^{*}$' if p >= 0.01 else ('$^{**}$' if p >= 0.001 else '$^{***}$'))


L = [r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
     r' & \multicolumn{5}{c}{Injected nonlinear dependence} & \multicolumn{2}{c}{Standard drift} \\',
     r'\cmidrule(lr){2-6}\cmidrule(lr){7-8}',
     r'Parts & FA & X-shape & U-shape & Periodic & F1 & FA & F1 \\', r'\midrule']
h5 = mt[(mt.regime == 'hidden') & (mt.level == 0.5)]
hx = dict((a, h5[h5.action == a].groupby('conf').f1.mean()) for a in ['xdep', 'udep', 'cosdep'])
s5 = summ[summ.level == 0.5].set_index(['regime', 'conf'])
cols = [[hx[a][m] for m in CONF] for a in ['xdep', 'udep', 'cosdep']] + \
       [[s5.loc[('hidden', m), 'f1'] for m in CONF], [s5.loc[('standard', m), 'f1'] for m in CONF]]
cb = [fmt_row(c) for c in cols]
for i, m in enumerate(CONF):
    ph = '' if m == DEP else stars(pm[('hidden', 0.5)].loc[m, 'p_holm'])
    ps = '' if m == DEP else stars(pm[('standard', 0.5)].loc[m, 'p_holm'])
    L.append(CLBL[m] + ' & %.2f & ' % s5.loc[('hidden', m), 'fa'] + ' & '.join([cb[0][i], cb[1][i], cb[2][i], cb[3][i] + ph]) +
             ' & %.2f & ' % s5.loc[('standard', m), 'fa'] + cb[4][i] + ps + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_matched.tex', L)
for rg, rk in [('hidden', 'H'), ('standard', 'S')]:
    for m in CONF:
        num('M%s%sFone' % (rk, KEY[m]), s5.loc[(rg, m), 'f1'], '{:.3f}'); num('M%s%sFA' % (rk, KEY[m]), s5.loc[(rg, m), 'fa'])
        if m != DEP:
            r = pm[(rg, 0.5)].loc[m]
            num('M%sDiff%s' % (rk, KEY[m]), r['diff'], '{:+.3f}'); num('M%sP%s' % (rk, KEY[m]), prel(r.p_holm))
            if m == 'LHRD':
                num('M%sLMinusDep' % rk, -r['diff'], '{:.3f}')
    num('M%sFAmin' % rk, s5.xs(rg).fa.min()); num('M%sFAmax' % rk, s5.xs(rg).fa.max())
    allfa = summ[summ.regime == rg]
    num('M%sFAdevMax' % rk, (allfa.fa - 100 * allfa.level / 100).abs().max())
lt = pd.DataFrame([t for t in TESTS if t['family'].endswith('light')]).set_index('family')
for rg, rk in [('hidden', 'H'), ('standard', 'S')]:
    r = lt.loc['matched-%s-0.50-light' % rg]
    num('M%sLightDiff' % rk, r['diff'], '{:+.3f}'); num('M%sLightP' % rk, prel(r.p_holm))
# does the ordering hold at every matched level?
for rg, rk in [('hidden', 'H'), ('standard', 'S')]:
    wins = [pm[(rg, lev)].loc[XI, 'diff'] > 0 and pm[(rg, lev)].loc[DEP4, 'diff'] > 0 for lev in sorted(mt.level.unique())]
    num('M%sDepBeatsXiDepFourAllLevels' % rk, 'yes' if all(wins) else 'no', '{}')
for rg, rk in [('hidden', 'H')]:
    for m, k in [(XI, 'Xi'), (DEP4, 'DepFour')]:
        num('M%sPmax%s' % (rk, k), prel(max(pm[(rg, lev)].loc[m, 'p_holm'] for lev in sorted(mt.level.unique()))))
        num('M%sDiffMin%s' % (rk, k), min(pm[(rg, lev)].loc[m, 'diff'] for lev in sorted(mt.level.unique())), '{:+.3f}')

# supplement: all levels
L = [r'\begin{tabular}{@{}ll' + 'c' * len(CONF) + '@{}}', r'\toprule',
     r'Streams & Level & ' + ' & '.join(CLBL[m] for m in CONF) + r' \\', r'\midrule']
for rg, rl in [('hidden', 'Injected'), ('standard', 'Standard')]:
    for i, lev in enumerate(sorted(summ.level.unique())):
        r = summ[(summ.regime == rg) & (summ.level == lev)].set_index('conf')
        L.append((rl if i == 0 else '') + ' & %.2f FA & ' % lev + ' & '.join('%.2f' % r.loc[m, 'fa'] for m in CONF) + r' \\')
        L.append(' & %.2f F1 & ' % lev + ' & '.join(fmt_row([r.loc[m, 'f1'] for m in CONF])) + r' \\')
    L.append(r'\midrule' if rg == 'hidden' else r'\bottomrule')
L.append(r'\end{tabular}')
write(SUP, 'tab_matched_levels.tex', L)

# figure: F1 against validated false-alarm rate
col = {'LHRD': '#E69F00', XI: '#56B4E9', 'L+xi+H': '#009E73', DEP4: '#999999', DEP: '#000000'}
mk = {'LHRD': 's', XI: '^', 'L+xi+H': 'D', DEP4: 'v', DEP: 'o'}
nm = {'LHRD': 'LHRD', XI: r'$\xi$-only', 'L+xi+H': r'$L,\xi,H$', DEP4: r'LHRD-Dep without $H$', DEP: 'LHRD-Dep'}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3))
for a, (rg, title) in zip(axs, [('hidden', '(a) injected nonlinear dependence'), ('standard', '(b) standard drift')]):
    for m in ['LHRD', XI, 'L+xi+H', DEP4, DEP]:
        r = summ[(summ.regime == rg) & (summ.conf == m)].sort_values('level')
        a.plot(r.fa, r.f1, marker=mk[m], ms=3.5, color=col[m], lw=1.6 if m == DEP else 1.0, label=nm[m])
    a.set_title(title, fontsize=8); a.set_xlabel('validated false alarms per 100 chunks', fontsize=7)
    a.tick_params(labelsize=6.5); a.grid(alpha=.3)
axs[0].set_ylabel('test F1', fontsize=7); axs[1].legend(frameon=False, fontsize=6, loc='center right')
fig.tight_layout(pad=0.3); fig.savefig(FIG / 'fig_matched.pdf'); plt.close(fig)

# fixed-reference AUC (supplement + numbers)
fr = pd.read_csv('work_matched/fixedref_raw.csv', **RD)
fr['conf'] = fr.method.map(dict((v, k) for k, v in MAP_MATCHED.items()))
A = fr.groupby(['regime', 'action', 'conf']).auc.mean().unstack('conf')[CONF]
L = [r'\begin{tabular}{@{}l' + 'c' * len(CONF) + '@{}}', r'\toprule', r'Drift & ' + ' & '.join(CLBL[m] for m in CONF) + r' \\', r'\midrule']
for (rg, a), lab in [(('standard', 'shift'), 'Shift'), (('standard', 'scale'), 'Scale'), (('standard', 'normal'), 'Replaced by normal'),
                     (('standard', 'corr'), 'Correlation change'), (('hidden', 'udep'), 'U-shape injected'),
                     (('hidden', 'cosdep'), 'Periodic injected'), (('hidden', 'xdep'), 'X-shape injected')]:
    L.append(lab + ' & ' + ' & '.join(fmt_row(A.loc[(rg, a)].values, fmt='{:.3f}')) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_fixedref_auc.tex', L)
for m in CONF:
    num('AucX' + KEY[m], A.loc[('hidden', 'xdep'), m], '{:.3f}')

# ======================================================================= real-data streams, operational calibration
def comparators(regime):
    if regime == 'hidden':
        o = pd.read_csv('work_hidden/test_raw.csv', **RD)
        o = o[o.method.isin(ORIG)]
        ov = pd.read_csv('work_hidden/validation_raw.csv', usecols=['dataset', 'method', 'n_alarms', 'monitored'])
    else:
        o = pd.read_csv('numerical_results/stream_test_raw.csv', **RD)
        o = o[o.method.isin(ORIG) & (o.kind == 'virtual') & (o.drift_type != 'none')]
        ov = pd.read_csv('numerical_results/stream_validation_raw.csv', usecols=['dataset', 'method', 'n_alarms', 'monitored'])
    x = pd.concat([pd.read_csv(f, **RD) for f in sorted(glob.glob('work_xi/%s_*_test.csv' % regime))], ignore_index=True)
    if regime == 'standard':
        x = x[(x.kind == 'virtual') & (x.drift_type != 'none')]
    xv = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('work_xi/%s_*_validation.csv' % regime))], ignore_index=True)
    d5 = pd.read_csv('work_dep5/%s/test_raw.csv' % regime, **RD)
    d5 = d5[d5.method == 'LHRD-Dep5'].assign(method=DEP)
    if regime == 'standard':
        d5 = d5[(d5.kind == 'virtual') & (d5.drift_type != 'none')]
    d5v = pd.read_csv('work_dep5/%s/validation_raw.csv' % regime, **RD)
    d5v = d5v[d5v.method == 'LHRD-Dep5'].assign(method=DEP)
    keep = ['dataset', 'rep', 'scenario', 'action', 'drift_type', 'method', 'f1', 'recall', 'delay', 'f1_tol8']
    df = pd.concat([o[[c for c in keep if c in o]], x[[c for c in keep if c in x]], d5[keep]], ignore_index=True)
    v = pd.concat([ov, xv[['dataset', 'method', 'n_alarms', 'monitored']], d5v[['dataset', 'method', 'n_alarms', 'monitored']]])
    g = v.groupby('method')[['n_alarms', 'monitored']].sum()
    n = df.groupby('method').size()
    assert (n == n.max()).all() and set(n.index) == set(SHOW), n
    return df, 100 * g.n_alarms / g.monitored, d5v


h, faH, d5vH = comparators('hidden')
s, faS, d5vS = comparators('standard')
num('NHidden', '{:,}'.format(int((h.method == DEP).sum()))); num('NStd', '{:,}'.format(int((s.method == DEP).sum())))

ciH = an.summarize(h, ['method'], ['f1']).set_index('method')
recH = h.groupby('method').recall.mean()
dlyH = an.summarize(h, ['method'], ['delay']).set_index('method')['mean']
f1a = h.groupby(['action', 'method']).f1.mean().unstack(0)
pH = paired_family(h.groupby(['rep', 'method']).f1.mean().unstack('method'), DEP, OTHERS, 'hidden-operational', 881)
L = [r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
     r'Detector & X-shape & U-shape & Periodic & F1 (95\% CI) & Recall & Delay & FA \\', r'\midrule']
cols = [[f1a.loc[m, 'xdep'] for m in SHOW], [f1a.loc[m, 'udep'] for m in SHOW], [f1a.loc[m, 'cosdep'] for m in SHOW],
        [ciH.loc[m, 'mean'] for m in SHOW], [recH[m] for m in SHOW]]
cb = [fmt_row(c) for c in cols]
for i, m in enumerate(SHOW):
    ci = ciH.loc[m]
    st = '' if m == DEP else stars(pH.loc[m, 'p_holm'])
    L.append(LBL[m] + ' & ' + ' & '.join([cb[0][i], cb[1][i], cb[2][i],
                                          cb[3][i] + st + r' {\tiny(%.2f--%.2f)}' % (ci.ci95_low, ci.ci95_high), cb[4][i]]) +
             ' & %.1f & %.2f' % (dlyH.get(m, np.nan), faH[m]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_hidden_streams.tex', L)
num('HDep', ciH.loc[DEP, 'mean']); num('HDepLo', ciH.loc[DEP, 'ci95_low']); num('HDepHi', ciH.loc[DEP, 'ci95_high'])
num('HXi', ciH.loc[XI, 'mean']); num('HL', ciH.loc['LHRD', 'mean'])
num('HDiffXi', pH.loc[XI, 'diff'], '{:+.3f}'); num('HPXi', prel(pH.loc[XI, 'p_holm']))
num('HPOthersMax', prel(pH.drop(index=XI).p_holm.max()))
num('HFADep', faH[DEP]); num('HFAXi', faH[XI]); num('HFAmin', faH[SHOW].min()); num('HFAmax', faH[SHOW].max())
num('HDelayDep', dlyH[DEP], '{:.1f}'); num('HRecDep', recH[DEP])
for a, k in [('xdep', 'X'), ('udep', 'U'), ('cosdep', 'Cos')]:
    num('H%sDep' % k, f1a.loc[DEP, a]); num('H%sXi' % k, f1a.loc[XI, a]); num('H%sL' % k, f1a.loc['LHRD', a])
for dt, k in [('abrupt', 'Abr'), ('gradual', 'Grad'), ('recurrent', 'Recur')]:
    g = h[h.drift_type == dt].groupby('method')
    num('H%sDep' % k, g.f1.mean()[DEP]); num('H%sXi' % k, g.f1.mean()[XI])
    num('H%sDepTolEight' % k, g.f1_tol8.mean()[DEP]); num('H%sXiTolEight' % k, g.f1_tol8.mean()[XI])

ciS = an.summarize(s, ['method'], ['f1']).set_index('method')
f1s = s.groupby(['action', 'method']).f1.mean().unstack(0)
pS = paired_family(s.groupby(['rep', 'method']).f1.mean().unstack('method'), DEP, OTHERS, 'standard-operational', 882)
L = [r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
     r'Detector & Shift & Scale & Replacement & Correlation & F1 (95\% CI) & FA \\', r'\midrule']
cols = [[f1s.loc[m, a] for m in SHOW] for a in ['shift', 'scale', 'normal', 'corr']] + [[ciS.loc[m, 'mean'] for m in SHOW]]
cb = [fmt_row(c) for c in cols]
for i, m in enumerate(SHOW):
    ci = ciS.loc[m]
    st = '' if m == DEP else stars(pS.loc[m, 'p_holm'])
    L.append(LBL[m] + ' & ' + ' & '.join(cb[j][i] for j in range(4)) + ' & ' + cb[4][i] + st +
             r' {\tiny(%.2f--%.2f)}' % (ci.ci95_low, ci.ci95_high) + ' & %.2f' % faS[m] + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_standard_streams.tex', L)
num('SDep', ciS.loc[DEP, 'mean']); num('SDepLo', ciS.loc[DEP, 'ci95_low']); num('SDepHi', ciS.loc[DEP, 'ci95_high'])
num('SL', ciS.loc['LHRD', 'mean']); num('SXi', ciS.loc[XI, 'mean'])
num('SDiffL', pS.loc['LHRD', 'diff'], '{:+.3f}'); num('SPL', prel(pS.loc['LHRD', 'p_holm']))
num('SDiffXi', pS.loc[XI, 'diff'], '{:+.3f}'); num('SPXi', prel(pS.loc[XI, 'p_holm']))
others2 = pS.drop(index=['LHRD'])
num('SOthersMinDiff', others2['diff'].min()); num('SOthersPmax', prel(others2.p_holm.max()))
num('SFADep', faS[DEP]); num('SFAXi', faS[XI]); num('SFAmin', faS[SHOW].min()); num('SFAmax', faS[SHOW].max())
for a, k in [('shift', 'Shift'), ('scale', 'Scale'), ('normal', 'Repl'), ('corr', 'Corr')]:
    num('S%sDep' % k, f1s.loc[DEP, a]); num('S%sL' % k, f1s.loc['LHRD', a]); num('S%sXi' % k, f1s.loc[XI, a])

# Proposition 2 check on the streams: Chatterjee-only on shifts/scalings of whole chunks vs gradual mixtures
x_ = s[s.method == XI]
for a, k in [('shift', 'Shift'), ('scale', 'Scale')]:
    q = x_[x_.action == a]
    num('PropXi%sAR' % k, q[q.drift_type.isin(['abrupt', 'recurrent'])].f1.mean())
    num('PropXi%sGr' % k, q[q.drift_type == 'gradual'].f1.mean())

# realised false alarms by dominant component (validation streams of LHRD-Dep)
L = [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
     r'Streams & $L$ & $S$ & $D$ & $\xi$ & $H$ \\', r'\midrule', r'Nominal share & 0.40 & 0.15 & 0.15 & 0.15 & 0.15 \\']
for v, rl, rk in [(d5vH, 'Injected (realised)', 'H'), (d5vS, 'Standard (realised)', 'S')]:
    tot = v[['alarms_by_%s' % c for c in 'LSDXH']].sum()
    sh = tot / tot.sum()
    L.append(rl + ' & ' + ' & '.join('%.2f' % x for x in sh.values) + r' \\')
    for c, ck in zip('LSDXH', ['L', 'S', 'D', 'Xi', 'H']):
        num('FAShare%s%s' % (rk, ck), sh['alarms_by_%s' % c])
    num('FATotal' + rk, str(int(tot.sum())))
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_fa_shares.tex', L)

# ======================================================================= Friedman / Nemenyi (ten detectors)
blocks = pd.concat([s.assign(bench='standard'), h.assign(bench='hidden')], ignore_index=True)
M = blocks.groupby(['bench', 'dataset', 'scenario', 'method']).f1.mean().unstack('method')[SHOW].dropna()
k = len(SHOW)
q05 = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
num('NemenyiQ', q05, '{:.3f}')


def cd_panel(ax, ranks, CD, title):
    lo, hi = 1, k
    ax.set_xlim(lo - 2.6, hi + 2.6); ax.set_ylim(-0.05, 1.12); ax.axis('off')
    ax.text(lo - 2.6, 1.07, title, ha='left', fontsize=8, fontweight='bold')
    ax.plot([lo, hi], [0.85, 0.85], color='k', lw=0.8)
    for xx in range(lo, hi + 1):
        ax.plot([xx, xx], [0.85, 0.89], color='k', lw=0.8); ax.text(xx, 0.92, str(xx), ha='center', fontsize=6.5)
    ax.plot([hi - CD, hi], [1.03, 1.03], color='k', lw=1.2)
    ax.text(hi - CD / 2, 1.06, 'CD = %.2f' % CD, ha='center', fontsize=6.5)
    order = ranks.sort_values(); half = (k + 1) // 2
    for i, (m, r) in enumerate(order.items()):
        left = i < half
        y = 0.62 - 0.14 * (i if left else (k - 1 - i))
        xe = lo - 0.25 if left else hi + 0.25
        ax.plot([r, r, xe], [0.85, y, y], color='#0072B2' if m == DEP else '#555555', lw=0.8)
        ax.text(xe - 0.08 if left else xe + 0.08, y, '%s (%.2f)' % (m.replace(XI, 'xi-only'), r),
                ha='right' if left else 'left', va='center', fontsize=6.5, fontweight='bold' if m == DEP else 'normal')
    vals = order.values; cl = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if vals[jj] - vals[i] <= CD)
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n_, (i, j) in enumerate(cl):
        ax.plot([vals[i] - 0.04, vals[j] + 0.04], [0.78 - 0.04 * n_] * 2, color='k', lw=2.4, solid_capstyle='round')


fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.6))
for ax, bench, title in zip(axes, ['standard', 'hidden'], ['(a) standard drift', '(b) injected nonlinear dependence']):
    Mb = M.loc[bench]
    rb = Mb.rank(axis=1, ascending=False).mean()
    chi2, pF = stats.friedmanchisquare(*[Mb[m].values for m in SHOW])
    N = len(Mb); CD = q05 * np.sqrt(k * (k + 1) / (6 * N))
    key = bench.capitalize()
    num('Fr%sN' % key, str(N)); num('Fr%sChi' % key, chi2, '{:.1f}')
    num('Fr%sP' % key, '<10^{-10}' if pF < 1e-10 else '={:.2g}'.format(pF)); num('CD%s' % key, CD)
    num('Rank%sDep' % key, rb[DEP]); num('Rank%sL' % key, rb['LHRD']); num('Rank%sXi' % key, rb[XI])
    num('Rank%sBestName' % key, rb.idxmin().replace(XI, r'$\xi$-only'), '{}')
    num('Rank%sDepPos' % key, str(int((rb < rb[DEP]).sum()) + 1))
    num('Rank%sGap' % key, rb[DEP] - rb.drop(DEP).min())
    cd_panel(ax, rb, CD, title)
fig.tight_layout(pad=0.3, h_pad=0.6); fig.savefig(FIG / 'fig_cd.pdf'); plt.close(fig)

# ======================================================================= cost, ties, correlation check
c = pd.read_csv('work_go_no_go_2/cost.csv').pivot(index='method', columns='d', values='ms_per_chunk')
c.loc['L+xi+H (sum of parts)'] = c.loc['LHRD'] + c.loc['xi-max'] + c.loc['H-max']
rows_c = [('KS-max', 'KS-max'), ('MMD', 'MMD'), ('Energy', 'Energy'), ('Pair-Energy', 'Pair-Energy'), ('HRDD', 'HRDD'),
          ('LHRD', 'LHRD ($L$)'), ('xi-max', r'\quad $\xi$ part'), ('D-max', r'\quad $D$ part'), ('H-max', r'\quad $H$ part'),
          ('L+xi+H (sum of parts)', r'$L,\xi,H$ (sum of parts)'), ('LHRD-Dep', r'LHRD-Dep without $H$'), ('LHRD-Dep5', r'LHRD-Dep')]
L = [r'\begin{tabular}{@{}lccc@{}}', r'\toprule', r'Detector & $d=20$ & $d=40$ & $d=80$ \\', r'\midrule']
for m, lab in rows_c:
    L.append(lab + ' & ' + ' & '.join('%.1f' % c.loc[m, d] for d in [20, 40, 80]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(TAB, 'tab_cost.tex', L)
for d, w in [(20, 'Twenty'), (40, 'Forty'), (80, 'Eighty')]:
    num('CostDep' + w, c.loc['LHRD-Dep5', d], '{:.0f}'); num('CostL' + w, c.loc['LHRD', d], '{:.0f}')
    num('CostLXiH' + w, c.loc['L+xi+H (sum of parts)', d], '{:.0f}'); num('CostH' + w, c.loc['H-max', d], '{:.1f}')
    num('CostPE' + w, c.loc['Pair-Energy', d], '{:.0f}'); num('CostDepFour' + w, c.loc['LHRD-Dep', d], '{:.0f}')
num('CostSavePct', 100 * (1 - c.loc['L+xi+H (sum of parts)', 80] / c.loc['LHRD-Dep5', 80]), '{:.0f}')

tp = pd.read_csv('work_dep5/tie_permutation.csv', **RD)
num('TieXiFlipMax', 100 * tp[tp.component == 'X'].exceedance_flip_rate.max(), '{:.1f}')
num('TieXiFlipMin', 100 * tp[tp.component == 'X'].exceedance_flip_rate.min(), '{:.1f}')
num('TieOtherMax', tp[tp.component != 'X'].max_abs_change.max(), '{:.3g}')
num('TieCases', '{:,}'.format(int(tp[tp.component == 'X'].cases.sum())))
L = [r'\begin{tabular}{@{}llcccc@{}}', r'\toprule',
     r'Pool & Part & Share of pairs with ties & Median $|\Delta|$ & Max $|\Delta|$ & Decision flips \\', r'\midrule']
for _, r in tp.iterrows():
    L.append('%s & %s & %.2f & %.3f & %.3f & %.3f' % (r.dataset.replace('_', r'\_'), {'X': r'$\xi$'}.get(r.component, '$%s$' % r.component),
                                                    r.features_with_ties, r.median_abs_change, r.max_abs_change,
                                                    r.exceedance_flip_rate) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_ties.tex', L)

pc = pd.read_csv('work_matched/pearson_check_summary.csv')
a_ = pc[pc.dataset == 'all'].set_index('relation')
for rel, kk in [('xdep', 'X'), ('udep', 'U'), ('cosdep', 'Cos')]:
    num('Pear%sMed' % kk, a_.loc[rel, 'median_abs_pearson'], '{:.3f}'); num('Pear%sMax' % kk, a_.loc[rel, 'max_abs_pearson'], '{:.3f}')
num('PearPairs', '{:,}'.format(int(a_.pairs.iloc[0])))
o_ = pc[(pc.dataset != 'all') & (pc.dataset != 'elec')]; e_ = pc[pc.dataset == 'elec']
num('SpearMaxNoElec', o_.max_abs_spearman.max()); num('SpearMaxElec', e_.max_abs_spearman.max())

# ======================================================================= mechanism table and relation figure
me = pd.read_csv('work_extension/mechanism_effects.csv')
pcm = pd.read_fwf('work_extension/population_check.txt')
L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'Change of one pair & $\Delta$Pearson & $\Delta$Spearman & Location & Dispersion \\', r'\midrule']
for name, key, ck in [('X-shape', 'independent -> x (c=0.95)', ('x', 0.95)), ('U-shape', 'independent -> u (c=0.95)', ('u', 0.95)),
                      ('Periodic, 2 periods', 'independent -> cos2 (c=0.95)', ('cos2', 0.95)),
                      ('Periodic, 3 periods', 'independent -> cos3 (c=0.95)', ('cos3', 0.95)),
                      (r'Correlation $0.6\to0$', 'Gaussian rho 0.6 -> 0 (drop-one)', None)]:
    q = me[me.change == key].iloc[0]
    loc = max(q['sum location'], q['diff location']); dis = max(q['sum dispersion'], q['diff dispersion'])
    if ck:
        qq = pcm[(pcm.relation == ck[0]) & (pcm.strength == ck[1])]
        cstr = ' & '.join('$0.00$' if abs(v) < 0.005 else '$%+.2f$' % v for v in (float(qq.pearson.iloc[0]), float(qq.spearman.iloc[0])))
    else:
        cstr = '$%+.2f$ & $%+.2f$' % (-0.6, -6 / np.pi * np.arcsin(0.3))
    f = (lambda v, qq=q: (r'\textbf{%.3f}' % v) if v > qq.null_q99 else '%.3f' % v)
    L.append('%s & %s & %s & %s' % (name, cstr, f(loc), f(dis)) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_mechanism.tex', L)
num('NullQnn', me.null_q99.iloc[0], '{:.3f}')
for kk, key in [('X', 'independent -> x (c=0.95)'), ('U', 'independent -> u (c=0.95)'), ('Cos', 'independent -> cos2 (c=0.95)')]:
    q = me[me.change == key].iloc[0]
    num('Eff' + kk, max(q['sum location'], q['diff location'], q['sum dispersion'], q['diff dispersion']), '{:.3f}')

from extension_cases import nonlinear_y  # noqa: E402
rng = np.random.default_rng(1)
fig, axes = plt.subplots(1, 5, figsize=(6.2, 1.45))
for ax, (title, kk, flip) in zip(axes, [('X-shape', 'x', False), ('U-shape', 'u', False), ('Inverted U (mirrored)', 'u', True),
                                         ('Periodic, 2', 'cos2', False), ('Periodic, 3', 'cos3', False)]):
    xx = rng.standard_normal(600); yy = nonlinear_y(rng, xx, kk, 0.95)
    if flip:
        yy = -yy
    ax.scatter(xx, yy, s=1.2, color='#333333', alpha=0.6, linewidths=0)
    ax.set_title(title, fontsize=6.5); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    ax.set_aspect('equal')
fig.tight_layout(pad=0.3); fig.savefig(FIG / 'fig_types.pdf'); plt.close(fig)

# ======================================================================= copula alternative C (supplement)
L = [r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
     r'Configuration & Linear (m) & New corr.\ (u) & U/periodic (u) & Replaced & Mirrored & FA \\', r'\midrule']
for m, lab in [('C-only', r'$C$ only'), ('H-only', r'$H$ only'), ('D-only', r'$D$ only'), (XI, r'$\xi$ only'),
               ('L+S+D+xi+C', r'$L,S,D,\xi,C$'), (DEP, r'$L,S,D,\xi,H$ (LHRD-Dep)')]:
    v = [cls_mean('A', LIN, m), cls_mean('A', ['new-unmonitored'], m), cls_mean('A', UCU, m),
         cls_mean('B', ['u-to-x', 'u-to-cos2', 'cos2-to-u'], m), cls_mean('N', ['u-to-invu', 'cos2-to-invcos2'], m)]
    L.append(lab + ' & ' + ' & '.join('%.2f' % x for x in v) + ' & %.3f' % VFA[m][0] + r' \\')
    if m in ('C-only', 'H-only'):
        kk = m[0]
        num('Only%sUCu' % kk, v[2]); num('Only%sSwap' % kk, v[3]); num('Only%sMir' % kk, v[4]); num('Only%sNewU' % kk, v[1])
L += [r'\bottomrule', r'\end{tabular}']
write(SUP, 'tab_copula_c.tex', L)

# ======================================================================= write numbers and tests
(OUT / 'numbers_v5.tex').write_text('% generated by make_tables_v5.py -- do not edit\n' +
                                    ''.join('\\newcommand{\\n%s}{%s}\n' % kv for kv in sorted(NUM.items())))
pd.DataFrame(TESTS).to_csv(OUT / 'tests_v5.csv', index=False)
print(len(NUM), 'numbers;', len(TESTS), 'tests; outputs in', OUT)
