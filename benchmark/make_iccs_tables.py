"""Tables, figures and in-text numbers of the ICCS paper, generated from raw results only.

Inputs
  controlled benchmark : work_go_no_go_2/{test_raw,null_raw,map_raw,ablation_raw,cost}.csv, results/validation_null_rates.csv
                         numerical_results/synthetic_validation_raw.csv (frozen cutoffs of the original methods)
                         work_extension/mechanism_effects.csv, population_check.txt
  real-data streams    : numerical_results/stream_{test,validation}_raw.csv (original study, ten detectors)
                         work_streams/{test,validation}_raw.csv  (LHRD-Dep on the same streams)
                         work_hidden/{test,validation}_raw.csv   (hidden dependence drift, all detectors)
Run: python make_iccs_tables.py  ->  paper_iccs/{tables,figures}/, paper_iccs/numbers.tex
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('LHRD_WORK_DIR', str(HERE / 'work'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import analyze as an  # noqa: E402

OUT = HERE / 'paper_iccs'
TAB, FIG = OUT / 'tables', OUT / 'figures'
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
RD = dict(keep_default_na=False, na_values=[''])
NUM = {}
DEP = 'LHRD-Dep'
SHOW = ['KS-max', 'MMD', 'Energy', 'HRDD', 'Pair-Energy', 'Pearson-max', 'Spearman-max', 'LHRD', DEP]
LBL = {m: m for m in SHOW}
LBL[DEP] = r'\textbf{LHRD-Dep}'
OTHERS = [m for m in SHOW if m != DEP]


def num(key, value, fmt='{:.2f}'):
    assert key not in NUM, 'macro defined twice: ' + key
    NUM[key] = value if isinstance(value, str) else fmt.format(value)


def fmt_row(vals, fmt='{:.2f}', floor=None):
    s = [fmt.format(v) if np.isfinite(v) else '--' for v in vals]
    nums = [float(x) for x in s if x != '--']
    if not nums:
        return s
    top = max(nums)
    ok = floor is None or top > floor
    return [r'\textbf{' + x + '}' if ok and x != '--' and float(x) == top else x for x in s]


def prel(p):
    """p-value with its relation sign, e.g. '<0.001' or '=0.012' (macro used as p\\nX in math mode)."""
    return '<0.001' if p < 0.001 else '=%.3f' % p


def write(name, lines):
    (TAB / name).write_text('\n'.join(lines) + '\n')


# =============================================================== controlled benchmark
t2 = pd.read_csv('work_go_no_go_2/test_raw.csv', **RD).replace({'method': {'LHRD+S+D+Xi': DEP}})
t2['ref'] = t2.d * 1000 + t2.rep
DET = t2[t2.method.isin(SHOW)].pivot_table(index=['part', 'case'], columns='method', values='detected', aggfunc='mean')[SHOW]
A = DET.loc['A']; B = DET.loc['B'].drop(index='null')
num('NrefPerD', str(int(t2[t2.part == 'A'].groupby('d').rep.nunique().iloc[0])))

GROUPS = [
    ('Marginal change', [('marginal-one', 'Shift of one feature'), ('marginal-shared', 'Shift of two features'),
                         ('scale-one', 'Scale of one feature')]),
    ('Linear dependence change', [('drop-one', 'Correlation removed'), ('reverse-one', 'Correlation reversed'),
                                  ('drop-two-disjoint', 'Two removed, disjoint'), ('drop-two-overlap', 'Two removed, overlapping'),
                                  ('new-monitored', 'New correlation (m)'), ('new-unmonitored', 'New correlation (u)')]),
    ('Hidden dependence drift appears', [('nonlinear-monitored', 'X-shape (m)'), ('nonlinear-unmonitored', 'X-shape (u)'),
                                         ('nl-u-monitored', 'U-shape (m)'), ('nl-u-unmonitored', 'U-shape (u)'),
                                         ('nl-cos2-monitored', 'Cosine, 2 periods (m)'), ('nl-cos2-unmonitored', 'Cosine, 2 periods (u)'),
                                         ('nl-cos3-monitored', 'Cosine, 3 periods (m)'), ('nl-cos3-unmonitored', 'Cosine, 3 periods (u)')]),
    ('Correlated nonlinear dependence appears', [('nl-sin1-monitored', 'Sine (m)'), ('nl-sin1-unmonitored', 'Sine (u)')]),
    ('Weaker hidden drift (m)', [('nl-x-monitored-c0.8', 'X-shape, $c=0.8$'), ('nl-u-monitored-c0.8', 'U-shape, $c=0.8$'),
                                 ('nl-cos2-monitored-c0.8', 'Cosine 2, $c=0.8$'), ('nl-x-monitored-c0.6', 'X-shape, $c=0.6$'),
                                 ('nl-u-monitored-c0.6', 'U-shape, $c=0.6$'), ('nl-cos2-monitored-c0.6', 'Cosine 2, $c=0.6$')]),
    ('Copula shape change, same correlation', [('shape-mixture', 'Gaussian $\\to$ mixture'), ('shape-clayton', 'Gaussian $\\to$ Clayton')]),
    ('Dependence and marginal change', [('mixed', 'Removed + shift'), ('mixed-scale', 'Removed + scale'),
                                        ('mixed-incident', 'Removed + shift of a member'), ('mixed-two-shift', 'Removed + two shifts'),
                                        ('mixed-nonlinear', 'U-shape + shift')]),
    ('Change of an existing hidden dependence', [('u-weaken', 'U-shape weakens'), ('u-vanish', 'U-shape vanishes'),
                                                 ('u-to-x', r'U $\to$ X'), ('u-to-cos2', r'U $\to$ cosine 2'),
                                                 ('cos2-weaken', 'Cosine 2 weakens'), ('cos2-vanish', 'Cosine 2 vanishes'),
                                                 ('cos2-to-u', r'Cosine 2 $\to$ U')]),
]
HID = ['nonlinear-monitored', 'nonlinear-unmonitored', 'nl-u-monitored', 'nl-u-unmonitored', 'nl-cos2-monitored',
       'nl-cos2-unmonitored', 'nl-cos3-monitored', 'nl-cos3-unmonitored']
UCOS = ['nl-u-monitored', 'nl-u-unmonitored', 'nl-cos2-monitored', 'nl-cos2-unmonitored', 'nl-cos3-monitored', 'nl-cos3-unmonitored']
LIN = ['drop-one', 'reverse-one', 'drop-two-disjoint', 'drop-two-overlap', 'new-monitored']

refcol = t2[(t2.part == 'A') & t2.method.isin(SHOW)].drop(columns=['rep']).rename(columns={'ref': 'rep'})
pA = an.paired(refcol, 'detected', base=DEP, refs=OTHERS, family='controlled')
pH = an.paired(refcol[refcol.case.isin(HID)], 'detected', base=DEP, refs=OTHERS, family='controlled-hidden')
pA.to_csv(OUT / 'tests_controlled.csv', index=False); pH.to_csv(OUT / 'tests_controlled_hidden.csv', index=False)
num('CtrlPmax', prel(pA.p_holm.max())); num('CtrlHidPmax', prel(pH.p_holm.max()))

val = pd.read_csv('numerical_results/synthetic_validation_raw.csv')
nullG = {m: val[val.method == m].detected.mean() for m in OTHERS}
# LHRD-Dep: validation null rate of the full variant in ablation.py (same cutoffs as the stored LHRD+S+D+Xi alarms)
_ab = pd.read_csv('work_go_no_go_2/ablation_raw.csv', **RD)
nullG[DEP] = _ab[_ab.variant == 'LHRD-Dep (full)'].groupby('d').null_rate.first().mean()
nullB = {m: DET.loc[('B', 'null'), m] for m in SHOW}

L = [r'\begin{tabular}{@{}l' + 'c' * len(SHOW) + '@{}}', r'\toprule',
     'Change & ' + ' & '.join(r'\rotatebox{65}{' + LBL[m] + '}' for m in SHOW) + r' \\', r'\midrule']
ncase = 0
for gi, (gname, cases) in enumerate(GROUPS):
    if gi:
        L.append(r'\addlinespace[1pt]')
    L.append(r'\multicolumn{' + str(len(SHOW) + 1) + r'}{@{}l}{\textit{' + gname + r'}} \\')
    for case, lab in cases:
        part = 'B' if gname.startswith('Change of an existing') else 'A'
        r = DET.loc[(part, case)]
        L.append(r'\quad ' + lab + ' & ' + ' & '.join(fmt_row([r[m] for m in SHOW], floor=0.10)) + r' \\')
        ncase += 1
L.append(r'\midrule')
L.append(r'Mean, hidden drift appears (8) & ' + ' & '.join(fmt_row([A.loc[HID, m].mean() for m in SHOW])) + r' \\')
L.append(r'Mean, Part A (32) & ' + ' & '.join(fmt_row([A[m].mean() for m in SHOW])) + r' \\')
L.append(r'Mean, Part B (7) & ' + ' & '.join(fmt_row([B[m].mean() for m in SHOW])) + r' \\')
L.append(r'False alarms, Gaussian ref. & ' + ' & '.join('{:.3f}'.format(nullG[m]) for m in SHOW) + r' \\')
L.append(r'False alarms, nonlinear ref. & ' + ' & '.join('{:.3f}'.format(nullB[m]) for m in SHOW) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write('tab_controlled.tex', L)
num('NCases', str(ncase))
for k, case in [('X', 'nonlinear-monitored'), ('Xu', 'nonlinear-unmonitored'), ('U', 'nl-u-monitored'), ('Uu', 'nl-u-unmonitored'),
                ('CosTwo', 'nl-cos2-monitored'), ('CosThree', 'nl-cos3-monitored'), ('Scale', 'scale-one'), ('Drop', 'drop-one'),
                ('Ueight', 'nl-u-monitored-c0.8'), ('CosEight', 'nl-cos2-monitored-c0.8'), ('Usix', 'nl-u-monitored-c0.6'),
                ('Mix', 'shape-mixture'), ('Clay', 'shape-clayton'), ('NewU', 'new-unmonitored'), ('Sin', 'nl-sin1-monitored')]:
    for m, mk in [('LHRD', 'L'), (DEP, 'Dep'), ('Spearman-max', 'S'), ('Pearson-max', 'P'), ('KS-max', 'K'), ('MMD', 'M'),
                  ('Energy', 'E'), ('HRDD', 'H'), ('Pair-Energy', 'PE')]:
        num('C%s%s' % (k, mk), A.loc[case, m])
num('CHidDep', A.loc[HID, DEP].mean()); num('CHidBest', max(A.loc[HID, m].mean() for m in OTHERS))
num('CHidBestName', max(OTHERS, key=lambda m: A.loc[HID, m].mean()))
num('CUCosDep', A.loc[UCOS, DEP].mean())
num('CAllDep', A[DEP].mean()); num('CAllBest', max(A[m].mean() for m in OTHERS))
num('CAllBestName', max(OTHERS, key=lambda m: A[m].mean()))
num('CAllL', A['LHRD'].mean())
num('CBDep', B[DEP].mean()); num('CBBest', max(B[m].mean() for m in OTHERS))
for m, mk in [(DEP, 'Dep'), ('Pearson-max', 'P'), ('Spearman-max', 'S'), ('LHRD', 'L')]:
    num('CLin%s' % mk, A.loc[LIN, m].mean())
num('CUWorst', max(A.loc[UCOS, m].max() for m in OTHERS))
num('CShapeMax', max(A.loc[['shape-mixture', 'shape-clayton'], m].max() for m in SHOW))
num('NullMin', min(min(nullG.values()), min(nullB.values())), '{:.3f}')
num('NullMax', max(max(nullG.values()), max(nullB.values())), '{:.3f}')
num('NullDep', nullG[DEP], '{:.3f}')


# =============================================================== real-data streams: helpers
def load_streams():
    keep = ('dataset', 'rep', 'scenario', 'action', 'kind', 'drift_type', 'method', 'f1', 'recall', 'precision', 'delay',
            'n_alarms', 'loc_top1')
    s = pd.read_csv('numerical_results/stream_test_raw.csv', usecols=lambda c: c in keep)
    d = pd.read_csv('work_streams/test_raw.csv', usecols=lambda c: c in keep)
    s = pd.concat([s, d], ignore_index=True)
    return s[(s.kind == 'virtual') & (s.drift_type != 'none') & s.method.isin(SHOW)].copy()


def fa_per100(paths):
    v = pd.concat([pd.read_csv(p, usecols=['dataset', 'method', 'n_alarms', 'monitored']) for p in paths], ignore_index=True)
    g = v[v.method.isin(SHOW)].groupby('method')[['n_alarms', 'monitored']].sum()
    return 100 * g.n_alarms / g.monitored


def mean_ci(df, metric, groups):
    return an.summarize(df, groups, [metric]).set_index(groups)


# =============================================================== hidden dependence drift on real data
h = pd.read_csv('work_hidden/test_raw.csv', **RD)
h = h[h.method.isin(SHOW)].copy()
faH = fa_per100(['work_hidden/validation_raw.csv'])
f1a = h.groupby(['action', 'method']).f1.mean().unstack(0)
ciH = mean_ci(h, 'f1', ['method'])
rec = h.groupby('method').recall.mean()
dly = an.summarize(h, ['method'], ['delay']).set_index('method')['mean']
pHs = an.paired(h, 'f1', base=DEP, refs=OTHERS, family='hidden-streams')
pHs.to_csv(OUT / 'tests_hidden_streams.csv', index=False)
L = [r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
     r'Detector & X-shape & U-shape & Cosine & F1 (95\% CI) & Recall & Delay & FA/100 \\', r'\midrule']
cols = [[f1a.loc[m, 'xdep'] for m in SHOW], [f1a.loc[m, 'udep'] for m in SHOW], [f1a.loc[m, 'cosdep'] for m in SHOW],
        [ciH.loc[m, 'mean'] for m in SHOW], [rec[m] for m in SHOW]]
colsb = [fmt_row(c) for c in cols]
for i, m in enumerate(SHOW):
    ci = ciH.loc[m]
    f1s = colsb[3][i] + r' {\scriptsize(' + '%.2f--%.2f' % (ci.ci95_low, ci.ci95_high) + ')}'
    L.append(LBL[m] + ' & ' + ' & '.join([colsb[0][i], colsb[1][i], colsb[2][i], f1s, colsb[4][i]]) +
             ' & %.1f & %.2f' % (dly.get(m, np.nan), faH[m]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write('tab_hidden_streams.tex', L)
num('HDep', ciH.loc[DEP, 'mean']); num('HDepLo', ciH.loc[DEP, 'ci95_low']); num('HDepHi', ciH.loc[DEP, 'ci95_high'])
best_h = max(OTHERS, key=lambda m: ciH.loc[m, 'mean'])
num('HBest', ciH.loc[best_h, 'mean']); num('HBestName', best_h)
num('HL', ciH.loc['LHRD', 'mean']); num('HRecDep', rec[DEP]); num('HDelayDep', dly[DEP], '{:.1f}')
for act, k in [('xdep', 'X'), ('udep', 'U'), ('cosdep', 'Cos')]:
    num('H%sDep' % k, f1a.loc[DEP, act]); num('H%sBest' % k, max(f1a.loc[m, act] for m in OTHERS))
num('HPmax', prel(pHs.p_holm.max()))
num('HFAmin', faH[SHOW].min()); num('HFAmax', faH[SHOW].max()); num('HFADep', faH[DEP])
num('NHidden', '{:,}'.format(h[h.method == DEP].shape[0]))
for dt, k_ in [('abrupt', 'Abr'), ('gradual', 'Grad'), ('recurrent', 'Recur')]:
    g = h[h.drift_type == dt].groupby('method')
    num('H%sDep' % k_, g.f1.mean()[DEP]); num('H%sBest' % k_, g.f1.mean()[OTHERS].max())
    num('H%sDepTolEight' % k_, g.f1_tol8.mean()[DEP]); num('H%sBestTolEight' % k_, g.f1_tol8.mean()[OTHERS].max())
num('HDepTolEight', h[h.method == DEP].f1_tol8.mean())
if 'loc_top1' in h.columns:
    hl = h[(h.method == DEP) & h.loc_top1.notna()]
    if len(hl):
        num('HLocDep', hl.loc_top1.mean())

# =============================================================== standard drift on real data (original benchmark)
s = load_streams()
faS = fa_per100(['numerical_results/stream_validation_raw.csv', 'work_streams/validation_raw.csv'])
f1s = s.groupby(['action', 'method']).f1.mean().unstack(0)
ciS = mean_ci(s, 'f1', ['method'])
pSs = an.paired(s, 'f1', base=DEP, refs=OTHERS, family='standard-streams')
pSs.to_csv(OUT / 'tests_standard_streams.csv', index=False)
L = [r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
     r'Detector & Shift & Scale & Replacement & Correlation & F1 (95\% CI) & FA/100 \\', r'\midrule']
cols = [[f1s.loc[m, a] for m in SHOW] for a in ['shift', 'scale', 'normal', 'corr']] + [[ciS.loc[m, 'mean'] for m in SHOW]]
colsb = [fmt_row(c) for c in cols]
for i, m in enumerate(SHOW):
    ci = ciS.loc[m]
    L.append(LBL[m] + ' & ' + ' & '.join(colsb[j][i] for j in range(4)) + ' & ' + colsb[4][i] +
             r' {\scriptsize(' + '%.2f--%.2f' % (ci.ci95_low, ci.ci95_high) + ')}' + ' & %.2f' % faS[m] + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write('tab_standard_streams.tex', L)
num('SDep', ciS.loc[DEP, 'mean']); num('SDepLo', ciS.loc[DEP, 'ci95_low']); num('SDepHi', ciS.loc[DEP, 'ci95_high'])
num('SL', ciS.loc['LHRD', 'mean']); num('SLLo', ciS.loc['LHRD', 'ci95_low']); num('SLHi', ciS.loc['LHRD', 'ci95_high'])
others_noL = [m for m in OTHERS if m != 'LHRD']
best_s = max(others_noL, key=lambda m: ciS.loc[m, 'mean'])
num('SBest', ciS.loc[best_s, 'mean']); num('SBestName', best_s)
for a, k in [('shift', 'Shift'), ('scale', 'Scale'), ('normal', 'Repl'), ('corr', 'Corr')]:
    num('S%sDep' % k, f1s.loc[DEP, a]); num('S%sL' % k, f1s.loc['LHRD', a]); num('S%sS' % k, f1s.loc['Spearman-max', a])
    num('S%sBest' % k, max(f1s.loc[m, a] for m in OTHERS))
num('SFADep', faS[DEP]); num('SFAmin', faS[SHOW].min()); num('SFAmax', faS[SHOW].max())
pl = pSs.set_index('reference')
num('SvsLdiff', pl.loc['LHRD', 'difference'], '{:+.3f}'); num('SvsLp', prel(pl.loc['LHRD', 'p_holm']))
num('SvsOthersPmax', prel(pl.drop(index='LHRD').p_holm.max()))
num('SvsOthersMinDiff', pl.drop(index='LHRD').difference.min())
num('NStd', '{:,}'.format(s[s.method == DEP].shape[0]))

# =============================================================== Friedman + Nemenyi, per real-data benchmark
blocks = pd.concat([s.assign(bench='standard'), h.assign(bench='hidden')], ignore_index=True)
M = blocks.groupby(['bench', 'dataset', 'scenario', 'method']).f1.mean().unstack('method')[SHOW].dropna()
k = len(SHOW)
q05 = {9: 3.102}[k]                        # Nemenyi critical value, alpha = 0.05 (Demsar 2006)


def cd_panel(ax, ranks, CD, title):
    """Critical-difference diagram (Demsar 2006): rank 1 on the left; best half labelled left, rest right."""
    lo, hi = 1, k
    ax.set_xlim(lo - 2.6, hi + 2.6); ax.set_ylim(-0.05, 1.12); ax.axis('off')
    ax.text(lo - 2.6, 1.07, title, ha='left', fontsize=8, fontweight='bold')
    ax.plot([lo, hi], [0.85, 0.85], color='k', lw=0.8)
    for x in range(lo, hi + 1):
        ax.plot([x, x], [0.85, 0.89], color='k', lw=0.8); ax.text(x, 0.92, str(x), ha='center', fontsize=6.5)
    ax.plot([hi - CD, hi], [1.03, 1.03], color='k', lw=1.2)
    ax.text(hi - CD / 2, 1.06, 'CD = %.2f' % CD, ha='center', fontsize=6.5)
    order = ranks.sort_values(); half = (k + 1) // 2
    for i, (m, r) in enumerate(order.items()):
        left = i < half
        y = 0.62 - 0.14 * (i if left else (k - 1 - i))
        xe = lo - 0.25 if left else hi + 0.25
        col = '#0072B2' if m == DEP else '#555555'
        ax.plot([r, r, xe], [0.85, y, y], color=col, lw=0.8)
        ax.text(xe - 0.08 if left else xe + 0.08, y, '%s (%.2f)' % (m, r), ha='right' if left else 'left', va='center',
                fontsize=6.5, fontweight='bold' if m == DEP else 'normal', color='k')
    vals = order.values; cl = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if vals[jj] - vals[i] <= CD)
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n_, (i, j) in enumerate(cl):
        yy = 0.78 - 0.04 * n_
        ax.plot([vals[i] - 0.04, vals[j] + 0.04], [yy, yy], color='k', lw=2.4, solid_capstyle='round')


fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.6))
for ax, bench, title in zip(axes, ['standard', 'hidden'], ['(a) standard drift', '(b) hidden dependence drift']):
    Mb = M.loc[bench]
    rb = Mb.rank(axis=1, ascending=False).mean()
    chi2, pF = stats.friedmanchisquare(*[Mb[m].values for m in SHOW])
    N = len(Mb); CD = q05 * np.sqrt(k * (k + 1) / (6 * N))
    key = bench.capitalize()
    num('Fr%sN' % key, str(N)); num('Fr%sChi' % key, chi2, '{:.1f}')
    num('Fr%sP' % key, '<10^{-10}' if pF < 1e-10 else '={:.2g}'.format(pF)); num('CD%s' % key, CD)
    num('Rank%sDep' % key, rb[DEP]); num('Rank%sL' % key, rb['LHRD']); num('Rank%sBestName' % key, rb.idxmin())
    r2 = rb.drop(DEP).sort_values(); num('Rank%sSecondName' % key, r2.index[0]); num('Rank%sSecond' % key, r2.iloc[0])
    rb.sort_values().to_csv(OUT / ('average_ranks_%s.csv' % bench))
    cd_panel(ax, rb, CD, title)
fig.tight_layout(pad=0.3, h_pad=0.6); fig.savefig(FIG / 'fig_cd.pdf'); plt.close(fig)

# =============================================================== ablation (controlled benchmark)
ab = pd.read_csv('work_go_no_go_2/ablation_raw.csv', **RD)
AA = ab[ab.part == 'A'].pivot_table(index='case', columns='variant', values='detected')
MAR = ['marginal-one', 'marginal-shared', 'scale-one']; UC = ['nl-u-monitored', 'nl-cos2-monitored', 'nl-cos3-monitored']
UNM = ['new-unmonitored', 'nonlinear-unmonitored', 'nl-u-unmonitored', 'nl-cos2-unmonitored', 'nl-cos3-unmonitored', 'nl-sin1-unmonitored']
BB = ab[(ab.part == 'B') & (ab.case != 'null')].groupby('variant').detected.mean()
NU = ab.groupby('variant').null_rate.mean()
var = ['LHRD-Dep (full)', 'without LHRD', 'without Spearman', 'without D', 'without xi', 'LHRD only']
lab = {'LHRD-Dep (full)': r'LHRD-Dep (all four parts)', 'without LHRD': r'\quad without LHRD part',
       'without Spearman': r'\quad without Spearman part', 'without D': r'\quad without $D$ part',
       'without xi': r'\quad without $\xi$ part', 'LHRD only': r'LHRD alone'}
mat = np.array([[AA.loc[MAR, v].mean(), AA.loc[LIN, v].mean(), AA.loc['nonlinear-monitored', v], AA.loc[UC, v].mean(),
                 AA.loc[UNM, v].mean(), BB[v], AA[v].mean(), NU[v]] for v in var])
L = [r'\begin{tabular}{@{}lcccccccc@{}}', r'\toprule',
     r'Variant & Marginal & Linear & X & U, cos & Unmon. & Part B & All A & FA \\', r'\midrule']
cb = [fmt_row(mat[:, j]) for j in range(7)]
for i, v in enumerate(var):
    L.append(lab[v] + ' & ' + ' & '.join(cb[j][i] for j in range(7)) + ' & %.3f' % mat[i, 7] + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write('tab_ablation.tex', L)
for i, v in enumerate(var):
    key = {'LHRD-Dep (full)': 'Full', 'without LHRD': 'NoL', 'without Spearman': 'NoS', 'without D': 'NoD',
           'without xi': 'NoXi', 'LHRD only': 'Lonly'}[v]
    for j, g in enumerate(['Mar', 'Lin', 'X', 'UC', 'Unm', 'B', 'All']):
        num('Ab%s%s' % (key, g), mat[i, j])

# =============================================================== cost
if Path('work_go_no_go_2/cost.csv').exists():
    c = pd.read_csv('work_go_no_go_2/cost.csv').pivot(index='method', columns='d', values='ms_per_chunk')
    rows_c = ['KS-max', 'Pearson-max', 'Spearman-max', 'MMD', 'Energy', 'Pair-Energy', 'HRDD', 'LHRD', 'D-max', 'xi-max', 'LHRD-Dep']
    L = [r'\begin{tabular}{@{}lccc@{}}', r'\toprule', r'Detector & $d=20$ & $d=40$ & $d=80$ \\', r'\midrule']
    for m in rows_c:
        nm = {'D-max': r'\quad $D$ part (all pairs)', 'xi-max': r'\quad $\xi$ part (all pairs)', 'LHRD-Dep': r'\textbf{LHRD-Dep}'}.get(m, m)
        L.append(nm + ' & ' + ' & '.join('%.1f' % c.loc[m, d] for d in [20, 40, 80]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    write('tab_cost.tex', L)
    for d, w in [(20, 'Twenty'), (40, 'Forty'), (80, 'Eighty')]:
        num('CostDep' + w, c.loc['LHRD-Dep', d], '{:.0f}'); num('CostL' + w, c.loc['LHRD', d], '{:.0f}')

# =============================================================== mechanism table and figure of the relations
me = pd.read_csv('work_extension/mechanism_effects.csv')
pc = pd.read_fwf('work_extension/population_check.txt')
rows_m = [('X-shape', 'independent -> x (c=0.95)', ('x', 0.95)), ('U-shape', 'independent -> u (c=0.95)', ('u', 0.95)),
          ('Cosine, 2 periods', 'independent -> cos2 (c=0.95)', ('cos2', 0.95)),
          ('Cosine, 3 periods', 'independent -> cos3 (c=0.95)', ('cos3', 0.95)),
          (r'Correlation $0.6\to0$', 'Gaussian rho 0.6 -> 0 (drop-one)', None)]
L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'Change of one pair & $\Delta$Pearson & $\Delta$Spearman & Location & Dispersion \\',
     r'\midrule']
for name, key, ck in rows_m:
    q = me[me.change == key].iloc[0]
    loc = max(q['sum location'], q['diff location']); dis = max(q['sum dispersion'], q['diff dispersion'])
    if ck:
        qq = pc[(pc.relation == ck[0]) & (pc.strength == ck[1])]
        cstr = ' & '.join('$0.00$' if abs(v) < 0.005 else '$%+.2f$' % v for v in (float(qq.pearson.iloc[0]), float(qq.spearman.iloc[0])))
    else:
        rho = 0.6   # Gaussian pair (0, 1) of synthetic_cov; population Spearman of a Gaussian pair: (6/pi) asin(rho/2)
        cstr = '$%+.2f$ & $%+.2f$' % (-rho, -6 / np.pi * np.arcsin(rho / 2))
    f = lambda v: (r'\textbf{%.3f}' % v) if v > q.null_q99 else '%.3f' % v  # noqa: E731
    L.append('%s & %s & %s & %s' % (name, cstr, f(loc), f(dis)) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
write('tab_mechanism.tex', L)
num('NullQnn', me.null_q99.iloc[0], '{:.3f}'); num('NullMean', me.null_mean.iloc[0], '{:.3f}')
for k_, key in [('X', 'independent -> x (c=0.95)'), ('U', 'independent -> u (c=0.95)'), ('Cos', 'independent -> cos2 (c=0.95)')]:
    q = me[me.change == key].iloc[0]
    num('Eff' + k_, max(q['sum location'], q['diff location'], q['sum dispersion'], q['diff dispersion']), '{:.3f}')

from extension_cases import nonlinear_y  # noqa: E402
rng = np.random.default_rng(1)
fig, axes = plt.subplots(1, 4, figsize=(5.2, 1.45))
for ax, (title, kk) in zip(axes, [('X-shape', 'x'), ('U-shape', 'u'), ('Cosine, 2 periods', 'cos2'), ('Cosine, 3 periods', 'cos3')]):
    x = rng.standard_normal(600); y = nonlinear_y(rng, x, kk, 0.95)
    ax.scatter(x, y, s=1.2, color='#333333', alpha=0.6, linewidths=0)
    ax.set_title(title, fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    ax.set_aspect('equal')
fig.tight_layout(pad=0.3); fig.savefig(FIG / 'fig_types.pdf'); plt.close(fig)

(OUT / 'numbers.tex').write_text('% generated by make_iccs_tables.py -- do not edit\n' +
                                 ''.join(r'\newcommand{\n' + k_ + '}{' + v + '}\n' for k_, v in sorted(NUM.items())))
print(len(NUM), 'numbers; tables and figures in', OUT)
