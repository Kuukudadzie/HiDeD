"""Coverage across drift types and comparison at matched false-alarm rates (tables, figure and numbers).

Inputs
  original runs:   work_hidden/test_raw.csv (LHRD, LHRD-Dep), work_streams/test_raw.csv (LHRD-Dep),
                   numerical_results/stream_test_raw.csv (LHRD), work_xi/*_test.csv (Chatterjee-only, from the
                   supplementary run of P. Porwik)
  matched run:     work_matched/{test_raw,validation_raw,matching_raw}.csv from matched_fa.py   (optional)
  correlation check: work_matched/pearson_check_summary.csv from pearson_check.py                (optional)
Outputs (paper_iccs/)
  tables/tab_coverage.tex      F1 per drift type, mean over types and largest shortfall (95% seed-bootstrap CI).
                               Uses the matched run at 0.5 false alarms per 100 chunks when it exists, otherwise
                               the original runs (common calibration target, unequal realised false-alarm rates).
  tables/tab_matched.tex       validated false-alarm rate and F1 at each matched level (matched run only)
  figures/fig_matched.pdf      F1 against validated false-alarm rate (matched run only)
  numbers_coverage.tex         macros used in the text;  tests_coverage.csv  paired tests
Statistics: per-type means of per-stream F1 (tolerance 4); 95% intervals from 5000 bootstrap resamples of the 20
seed indices (all pools and scenarios of a seed kept together); paired sign-flip tests on seed-level differences
(49,999 flips) with Holm correction within each table.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
P = HERE / os.environ.get('PAPER_DIR', 'paper_iccs')
(P / 'tables').mkdir(parents=True, exist_ok=True); (P / 'figures').mkdir(parents=True, exist_ok=True)
M3 = ['LHRD', 'Chatterjee-only', 'LHRD-Dep']
TYPES = [('standard', 'shift', 'Shift'), ('standard', 'scale', 'Scale'), ('standard', 'normal', 'Replaced by normal'),
         ('standard', 'corr', 'Correlation change'), ('hidden', 'udep', 'U-shape (hidden)'),
         ('hidden', 'cosdep', 'Cosine (hidden)'), ('hidden', 'xdep', 'X-shape (hidden)')]
B, FLIPS = 5000, 49999
MACROS = {}


def num(k, v, fmt='%.2f'):
    assert k not in MACROS, k
    MACROS[k] = fmt % v if isinstance(v, (float, np.floating)) else str(v)


def prel(p):
    return '<0.001' if p < 0.001 else '=%.3f' % p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); out[j] = min(1.0, run)
    return out


def signflip(d, seed):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    obs = abs(d.mean()); s = rng.choice([-1.0, 1.0], size=(FLIPS, len(d)))
    return (1 + np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12)) / (FLIPS + 1)


# ------------------------------------------------------------------ data
def original():
    keep = ['regime', 'dataset', 'rep', 'scenario', 'action', 'drift_type', 'method', 'f1', 'recall']
    h = pd.read_csv('work_hidden/test_raw.csv'); h = h[h.method.isin(['LHRD', 'LHRD-Dep'])].assign(regime='hidden')
    s1 = pd.read_csv('work_streams/test_raw.csv'); s1 = s1[(s1.kind == 'virtual') & (s1.drift_type != 'none')]
    s2 = pd.read_csv('numerical_results/stream_test_raw.csv',
                     usecols=['dataset', 'rep', 'scenario', 'action', 'kind', 'drift_type', 'method', 'f1', 'recall'])
    s2 = s2[(s2.method == 'LHRD') & (s2.kind == 'virtual') & (s2.drift_type != 'none')]
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('work_xi/*_test.csv'))], ignore_index=True)
    x = x[(x.regime == 'hidden') | ((x.kind == 'virtual') & (x.drift_type != 'none'))]
    df = pd.concat([h.assign(regime='hidden'), s1.assign(regime='standard'), s2.assign(regime='standard'), x], ignore_index=True)[keep]
    n = df.groupby(['regime', 'method']).size().unstack()
    assert (n.loc['hidden'] == 900).all() and (n.loc['standard'] == 6600).all(), n
    return df


MDIR = HERE / os.environ.get('MATCHED_DIR', 'work_matched')


def matched():
    f = MDIR / 'test_raw.csv'
    if not f.exists():
        return None, None
    t = pd.read_csv(f); v = pd.read_csv(MDIR / 'validation_raw.csv')
    return t, v


# ------------------------------------------------------------------ coverage table
def type_means(df):
    return {(rg, act): df[(df.regime == rg) & (df.action == act)].groupby('method').f1.mean() for rg, act, _ in TYPES}


def coverage_stats(df):
    """per-type F1, equal-weight mean over types and largest shortfall from the best method, per method."""
    tm = type_means(df)
    F = pd.DataFrame({lab: tm[(rg, act)] for rg, act, lab in TYPES}).T[M3]
    short = F.max(axis=1).values[:, None] - F.values
    return F, F.mean(axis=0), pd.Series(short.max(axis=0), index=M3)


def boot(df, seed=5150):
    """Seed bootstrap via per-seed sums: resampling seed indices = weighting each seed by its multiplicity."""
    rng = np.random.default_rng(seed); reps = np.sort(df.rep.unique())
    lab = {(rg, act): l for rg, act, l in TYPES}
    d = df.assign(type=[lab[(a, b)] for a, b in zip(df.regime, df.action)])
    S = d.pivot_table(index='rep', columns=['type', 'method'], values='f1', aggfunc='sum').reindex(reps)
    C = d.pivot_table(index='rep', columns=['type', 'method'], values='f1', aggfunc='count').reindex(reps)
    tl = [l for _, _, l in TYPES]
    means, shorts = [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(reps), len(reps)), minlength=len(reps))
        F = np.array([[(w @ S[(t, m)].values) / (w @ C[(t, m)].values) for m in M3] for t in tl])
        means.append(F.mean(0)); shorts.append((F.max(1)[:, None] - F).max(0))
    return np.array(means), np.array(shorts)


def coverage_table(df, source):
    F, mean, short = coverage_stats(df)
    bm, bs = boot(df)
    ci = lambda a, j: (np.quantile(a[:, j], .025), np.quantile(a[:, j], .975))
    L = [r'\begin{tabular}{@{}lccc@{}}', r'\toprule', r'Drift type & LHRD & Chatterjee-only & \textbf{LHRD-Dep} \\', r'\midrule']
    for lab, row in F.iterrows():
        best = row.max()
        L.append(lab + ' & ' + ' & '.join((r'\textbf{%.2f}' if abs(v - best) < 5e-3 else '%.2f') % v for v in row.values) + r' \\')
    L.append(r'\midrule')
    L.append(r'Mean over the seven types & ' + ' & '.join('%.2f (%.2f--%.2f)' % ((mean[m],) + ci(bm, j)) for j, m in enumerate(M3)) + r' \\')
    L.append(r'Largest shortfall from the best & ' + ' & '.join('%.2f (%.2f--%.2f)' % ((short[m],) + ci(bs, j)) for j, m in enumerate(M3)) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    (P / 'tables' / 'tab_coverage.tex').write_text('\n'.join(L) + '\n')
    key = {'LHRD': 'L', 'Chatterjee-only': 'Xi', 'LHRD-Dep': 'Dep'}
    for j, m in enumerate(M3):
        num('nCovMean' + key[m], mean[m]); num('nCovShort' + key[m], short[m])
        lo, hi = ci(bs, j); num('nCovShort%sLo' % key[m], lo); num('nCovShort%sHi' % key[m], hi)
    for lab, row in F.iterrows():
        k = ''.join(ch for ch in ''.join(w.capitalize() for w in lab.replace('(hidden)', '').split()) if ch.isalpha())
        for m in M3:
            num('nCov%s%s' % (k, key[m]), row[m])
    # paired: seed-level differences of the equal-weight type mean and of the worst type
    rows = []
    for other in ['LHRD', 'Chatterjee-only']:
        dm = []
        for r, d in df.groupby('rep'):
            _, m, _ = coverage_stats(d); dm.append(m['LHRD-Dep'] - m[other])
        rows.append(dict(table='coverage', source=source, contrast='LHRD-Dep - %s (mean over types)' % other,
                         diff=float(np.mean(dm)), p=signflip(dm, 991 + len(rows))))
    num('nCovSource', source)
    # Proposition 2: shifts/scalings of every row (abrupt, recurrent) vs gradual mixtures, Chatterjee-only
    x = df[(df.method == 'Chatterjee-only') & (df.regime == 'standard')]
    for act, k in [('shift', 'Shift'), ('scale', 'Scale')]:
        a = x[x.action == act]
        num('nPropXi%sAR' % k, a[a.drift_type.isin(['abrupt', 'recurrent'])].f1.mean())
        num('nPropXi%sGr' % k, a[a.drift_type == 'gradual'].f1.mean())
    return rows


# ------------------------------------------------------------------ matched table
def matched_outputs(t, v):
    rows = []
    fa = v.groupby(['regime', 'method', 'level']).apply(lambda d: 100 * d.n_alarms.sum() / d.monitored.sum()).rename('fa').reset_index()
    t = t[(t.regime == 'hidden') | t.scenario.isin(original_scen())]
    f1 = t.groupby(['regime', 'method', 'level']).f1.mean().rename('f1').reset_index()
    tab = fa.merge(f1, on=['regime', 'method', 'level'])
    tab.to_csv(P / 'matched_summary.csv', index=False)
    L = [r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
         r' & & \multicolumn{2}{c}{LHRD} & \multicolumn{2}{c}{Chatterjee-only} & \multicolumn{2}{c}{\textbf{LHRD-Dep}} \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}', r'Streams & Level & FA & F1 & FA & F1 & FA & F1 \\', r'\midrule']
    for rg, rgl in [('hidden', 'Injected nonlinear'), ('standard', 'Standard')]:
        for i, lev in enumerate(sorted(tab.level.unique())):
            r = tab[(tab.regime == rg) & (tab.level == lev)].set_index('method')
            best = r.f1.max()
            cells = []
            for m in M3:
                cells += ['%.2f' % r.loc[m, 'fa'], (r'\textbf{%.2f}' if abs(r.loc[m, 'f1'] - best) < 5e-3 else '%.2f') % r.loc[m, 'f1']]
            L.append((rgl if i == 0 else '') + ' & %.2f & ' % lev + ' & '.join(cells) + r' \\')
        L.append(r'\midrule' if rg == 'hidden' else r'\bottomrule')
    L.append(r'\end{tabular}')
    (P / 'tables' / 'tab_matched.tex').write_text('\n'.join(L) + '\n')
    key = {'LHRD': 'L', 'Chatterjee-only': 'Xi', 'LHRD-Dep': 'Dep'}; rk = {'hidden': 'H', 'standard': 'S'}
    lk = {0.25: 'A', 0.5: 'B', 0.75: 'C', 1.0: 'D'}
    for _, r in tab.iterrows():
        num('nM%s%s%sFA' % (rk[r.regime], lk[r.level], key[r.method]), r.fa)
        num('nM%s%s%sFone' % (rk[r.regime], lk[r.level], key[r.method]), r.f1)
    # paired tests per regime and level
    seedm = t.groupby(['regime', 'level', 'method', 'rep']).f1.mean().unstack('method')
    for (rg, lev), d in seedm.groupby(level=['regime', 'level']):
        for other in ['LHRD', 'Chatterjee-only']:
            dd = (d['LHRD-Dep'] - d[other]).values
            rows.append(dict(table='matched', source='matched', regime=rg, level=lev, contrast='LHRD-Dep - %s' % other,
                             diff=float(dd.mean()), p=signflip(dd, 7000 + len(rows))))
    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'LHRD': '#E69F00', 'Chatterjee-only': '#56B4E9', 'LHRD-Dep': '#000000'}
    mk = {'LHRD': 's', 'Chatterjee-only': '^', 'LHRD-Dep': 'o'}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for a, (rg, title) in zip(ax, [('hidden', '(a) Injected nonlinear dependence'), ('standard', '(b) Standard drift')]):
        for m in M3:
            r = tab[(tab.regime == rg) & (tab.method == m)].sort_values('level')
            a.plot(r.fa, r.f1, marker=mk[m], color=col[m], lw=2 if m == 'LHRD-Dep' else 1.3, label=m)
        a.set_title(title, fontsize=10); a.set_xlabel('Validated false alarms per 100 chunks'); a.grid(alpha=.3)
    ax[0].set_ylabel('F1 (test streams)'); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(P / 'figures' / 'fig_matched.pdf'); plt.close(fig)
    return rows


def original_scen():
    s = pd.read_csv('work_streams/test_raw.csv', usecols=['scenario', 'kind', 'drift_type'])
    return set(s[(s.kind == 'virtual') & (s.drift_type != 'none')].scenario)


def pearson_numbers():
    f = HERE / 'work_matched' / 'pearson_check_summary.csv'
    if not f.exists():
        return
    s = pd.read_csv(f); a = s[s.dataset == 'all'].set_index('relation')
    for rel, k in [('xdep', 'X'), ('udep', 'U'), ('cosdep', 'Cos')]:
        num('nPear%sMed' % k, a.loc[rel, 'median_abs_pearson'], '%.3f'); num('nPear%sQnin' % k, a.loc[rel, 'q90_abs_pearson'], '%.3f')
        num('nPear%sMax' % k, a.loc[rel, 'max_abs_pearson'], '%.3f'); num('nSpear%sMax' % k, a.loc[rel, 'max_abs_spearman'], '%.3f')
    num('nPearPairs', int(a.pairs.iloc[0]), '%d')
    o = s[(s.dataset != 'all') & (s.dataset != 'elec')]; e = s[s.dataset == 'elec']
    num('nSpearMaxNoElec', o.max_abs_spearman.max(), '%.2f'); num('nSpearMaxElec', e.max_abs_spearman.max(), '%.2f')


def main():
    tests = []
    t, v = matched()
    if t is not None:
        tests += matched_outputs(t, v)
        lev = t[(t.level == 0.5)].copy()
        lev = lev[(lev.regime == 'hidden') | lev.scenario.isin(original_scen())]
        tests += coverage_table(lev, 'matched')
    else:
        tests += coverage_table(original(), 'original')
    pearson_numbers()
    tt = pd.DataFrame(tests)
    for tab, d in tt.groupby('table'):
        tt.loc[d.index, 'p_holm'] = holm(d.p.values)
    tt.to_csv(P / 'tests_coverage.csv', index=False)
    for i, r in tt.iterrows():
        if r.table == 'coverage':
            k = 'Xi' if 'Chatterjee' in r.contrast else 'L'
            num('nCovDiff%s' % k, r['diff']); num('nCovP%s' % k, prel(r.p_holm), '%s')
        else:
            k = 'Xi' if 'Chatterjee' in r.contrast else 'L'
            lk = {0.25: 'A', 0.5: 'B', 0.75: 'C', 1.0: 'D'}[r.level]
            num('nMDiff%s%s%s' % ('H' if r.regime == 'hidden' else 'S', lk, k), r['diff'])
            num('nMP%s%s%s' % ('H' if r.regime == 'hidden' else 'S', lk, k), prel(r.p_holm), '%s')
    (P / 'numbers_coverage.tex').write_text('% generated by make_coverage_tables.py -- do not edit\n' +
                                           ''.join('\\newcommand{\\%s}{%s}\n' % kv for kv in sorted(MACROS.items())))
    print(tt.round(4).to_string(index=False))
    print(open(P / 'tables' / 'tab_coverage.tex').read())
    print(len(MACROS), 'macros')


if __name__ == '__main__':
    main()
