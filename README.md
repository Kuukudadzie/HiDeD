# HiDeD: Detecting Hidden Dependence Drift in Multivariate Data Streams

Code, raw results and data for the paper

> B. M. Dadzie and P. Porwik, *Detecting Hidden Dependence Drift in Multivariate Data Streams with HiDeD*,
> submitted to ICCS 2027.

A pair of features can develop a nonlinear relationship while both marginal distributions and the Pearson and Spearman
correlations stay unchanged. HiDeD combines rank comparisons of features and pairwise projections (L) with Spearman
change (S), Hoeffding's D, Chatterjee's ξ and a two-sample test on a 4 × 4 rank grid (H), under one weighted-Bonferroni
false-alarm budget.

## Quick check (about 2 minutes, no long simulations)

```
python -m pip install -r requirements.txt
python unpack_data.py                 # unpacks the stored raw results (verify_all.py also does this)
python data/fetch_data.py taxi        # NYC taxi series for the supplementary mobility study (not redistributed here)
python verify_all.py                  # regenerates every table and checks the numbers printed in the paper
python make_figures.py                # redraws Figs. 1-3 into figures/
```
The raw results are stored as zip files (`benchmark/results_raw.zip`, `ablation/multi/simulation_outputs.zip`, `ablation/multi/timing_outputs.zip`).
`verify_all.py` runs each analysis on a temporary copy, compares the regenerated files with the stored ones
(numbers to 10⁻⁹) and checks the values printed in the paper. It ends with `ALL CHECKS PASSED` or lists what differs.
Add `--dsads data/DSADS_UCI.zip` (after `python data/fetch_data.py dsads`) to redo the motion pair screening from the
raw recordings as well.

## Names used in the code

The detector was developed under the working name LHRD-Dep, which the code and stored outputs keep.

| paper | code and CSV files |
|---|---|
| HiDeD | `LHRD-Dep`; `LHRD-Dep5` in some stream results |
| L-only | `LHRD` |
| ξ-only | `Chatterjee-only`, `xi-max`, `xi` |
| components | `L`, `S`, `D`, `xi`, `H`; configurations such as `L+xi+H` |

## Where each result comes from

| paper | folder | script | stored output |
|---|---|---|---|
| Fig. 1 | `figures/` | `plot_types.py` | `fig_types.pdf` |
| Section 3 projection check | `benchmark/` | `make_tables_v5.py` | `reference/supp/tab_mechanism.tex` |
| Section 4 run times | `benchmark/` | `make_tables_v5.py` (from `cost.py`) | `reference/tables/tab_cost.tex` |
| Table 1 (41 controlled cases) | `benchmark/` | `make_tables_v5.py` | `reference/tables/tab_controlled.tex` |
| Section 6.1–6.2 streams, Table 2 | `benchmark/` | `make_tables_v5.py` | `reference/tables/tab_matched.tex`, `reference/numbers_v5.tex`, `reference/tests_v5.csv` |
| Fig. 2 | `benchmark/` | `make_fig2_cd.py` | `figures/fig_cd.pdf` |
| Section 6.3 coverage (21 classes) | `benchmark/` | `make_tables_v5.py` | `reference/tables/tab_coverage.tex` |
| Section 6.3 simulation of 31 subsets | `ablation/` | `multi/analysis.py` (simulation: `multi/experiment.cs`) | `multi/ranking.csv`, `multi/cases.csv` |
| Table 3, Fig. 3 | `motion/` | `within.py`, `plot_fig3.py` (pair search: `screen.py`, `measure.py`) | `results.csv`, `shape.csv` |
| supplementary: walking record | `motion/` | `within.py`, `plot.py` | `within.csv`, `figures/supplementary/DSADS_U_X.pdf` |
| supplementary: calendar transitions in mobility records | `mobility/` | `study.py`, `paired.py`, `plot_daily.py` | `results.csv`, `paired.csv` |

The two supplementary analyses were part of an earlier, longer draft and are kept here with their checks; the ICCS version does not report them.
Each folder has its own README with the procedure. `benchmark/README.md` explains how to re-run the experiments from
scratch (about 4–5 hours on 12 cores); `benchmark/reference/number_ledger.csv` traces each of the 436 numbers produced
by `make_tables_v5.py` to its input files and code line.

## Requirements

Python 3.8 or later with NumPy, SciPy, pandas, Matplotlib and scikit-learn (used by the stream framework in `benchmark/source`). `requirements.txt` pins the versions on which the full
benchmark was run (Python 3.8). `verify_all.py` also passes with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0 and
Matplotlib 3.11. The re-simulation of the 31-subset study needs PowerShell 7 with .NET (see `ablation/README.md`).

## Data and licences

Code: BSD 3-Clause (`LICENSE`). Data keep the licences of their sources; please cite them.

| data | where | source | licence |
|---|---|---|---|
| Wine Quality, Breast Cancer Wisconsin, Electricity, NOAA weather, Covertype | `benchmark/source/data/` | see `benchmark/README.md` | as at source |
| Daily and Sports Activities (selected channels) | `motion/*.npy`, `motion/*.csv` | Barshan and Altun, UCI, https://doi.org/10.24432/C5C59F | CC BY 4.0 |
| Daily and Sports Activities (raw archive, 171 MB) | downloaded by `data/fetch_data.py dsads` | as above | CC BY 4.0 |
| Bike Sharing, `hour.csv` | `mobility/bike.csv` | Fanaee-T, UCI, https://doi.org/10.24432/C5W894 | CC BY 4.0 |
| NYC taxi passengers | downloaded by `data/fetch_data.py taxi` | Numenta Anomaly Benchmark; raw data NYC Taxi and Limousine Commission | NAB: AGPL-3.0 |

## Citation

See `CITATION.cff`.
