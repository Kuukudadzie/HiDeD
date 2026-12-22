# Controlled benchmark and semi-synthetic streams: Tables 1–2, Fig. 2, Sections 4–6

These are the scripts that produced the numbers in the paper, unchanged, together with all their raw outputs.
The raw outputs (`numerical_results/` and the `work_*` folders) are stored in `results_raw.zip`; run `python ../unpack_data.py` once to unpack them where the scripts expect them.
In the code and in the stored outputs the detector has its working name:

| paper (ICCS) | code and CSV files |
|---|---|
| HiDeD | `LHRD-Dep` in tables and `numbers_v5.tex`; `LHRD-Dep5` in the stream results of `work_dep5/` and `work_matched/` |
| L-only | `LHRD` |
| ξ-only | `Chatterjee-only`, `xi-max` |
| components L, S, D, ξ, H | `L`, `S`, `D`, `xi`, `H` (configurations such as `L+xi+H`) |
| (not in the paper) | `LHRD-Dep4`: an earlier four-part version without H |

## Rebuild every table and number from the stored results (about 30 s)

```
python make_tables_v5.py out      # out/tables, out/supp, out/figures, out/numbers_v5.tex, out/tests_v5.csv
python make_fig2_cd.py            # ../figures/fig_cd.pdf with the ICCS labels (HiDeD, L-only, ξ-only)
```
`reference/` holds the outputs used for the paper. `../verify_all.py` checks that all 436 numbers in
`numbers_v5.tex`, all 13 tables and the test results are regenerated exactly. `reference/number_ledger.csv` lists each
number with the input files and the line of `make_tables_v5.py` that computes it.

Where the paper's items come from:

| paper | output |
|---|---|
| Table 1 (41 controlled cases) | `tables/tab_controlled.tex`, per-case values in `supp/tab_controlled_cases.tex` |
| Table 2 (component ablation at 0.5 false alarms per 100 chunks) | `tables/tab_matched.tex`, `matched_summary.csv` |
| Section 6.2 stream F1, intervals, p-values | `numbers_v5.tex`, `tests_v5.csv`, `tables/tab_hidden_streams.tex`, `tables/tab_standard_streams.tex` |
| Section 6.3 largest shortfall over 21 classes | `tables/tab_coverage.tex` |
| Section 4 run times | `tables/tab_cost.tex` |
| Fig. 2 (critical-difference diagrams) | `make_fig2_cd.py` |
| Section 3 projection check (0.256, 0.040, 0.005, 0.001) | `supp/tab_mechanism.tex` |
| Section 6.1 Pearson/Spearman check of the injected relations | `numbers_v5.tex` (from `work_matched/pearson_check_summary.csv`) |

## Re-run the experiments from scratch

The experiments were run in three stages on a 12-core Windows laptop with Python 3.8 (versions in `../requirements.txt`).
Each script checks its inputs (the five data pools by MD5), is resumable, and skips jobs whose outputs exist.
**They write into the `work_*` folders here and overwrite the stored results, so work on a copy** and delete the
`work_*` folders you want recomputed.

| order | script | what | time on 12 cores |
|---|---|---|---|
| 1 | `RUN_ME_iccs.py` | controlled chunks (`run_go_no_go_2.py`), detector on the 7,000 standard streams (`stream_dep.py`), new streams with hidden dependence drift and all comparators (`hidden_streams.py`), cost | 40–60 min |
| 2 | `RUN_ME_matched.py` | Pearson/Spearman check (`pearson_check.py`), matched false-alarm rates (`matched_fa.py`) | 30–60 min |
| 3 | `RUN_ME_v5.py` | five-part detector: H and the mirrored cases (`copula_prototype.py`, `copula_eval.py`), streams (`dep5.py`), tie check (`tie_permutation.py`), matched rates for all eight configurations, cost | 2.5–3.5 h |
| 4 | `make_tables_v5.py` | tables, figures and numbers | 30 s |

`RUN_ME_iccs.py` and `RUN_ME_matched.py` also write intermediate tables of earlier drafts (`make_iccs_tables.py`,
`make_coverage_tables.py`); the paper uses only `make_tables_v5.py`. Each RUN_ME script ends by packing an upload zip;
that step can be ignored.

## Inputs from the original stream study

`source/` holds the stream framework and the five data pools of the original study by P. Porwik. Detector modules that the paper does not use were left out. `core_original.py`
is its unchanged `core.py`; the only change in `core.py` is a fall-back to `pyscores.py` (NumPy) when the C extension
`scores.c` is absent. `numerical_results/` holds that study's frozen cutoffs and the outputs of the ten original
detectors on the 7,000 standard streams, which the comparisons reuse.

| pool | source | features |
|---|---|---|
| `wine.csv` | Wine Quality, UCI, https://doi.org/10.24432/C56S3T | 11 |
| `breast_cancer.csv` | Breast Cancer Wisconsin (Diagnostic), UCI, https://doi.org/10.24432/C5DW2B (as shipped with scikit-learn) | 30 |
| `elec.csv` | Electricity (Harries 1999), scikit-multiflow `streaming-datasets` | 6 |
| `weather.csv` | NOAA weather (Elwell and Polikar 2011), scikit-multiflow `streaming-datasets` | 8 |
| `covtype10.csv` | Covertype, UCI, https://doi.org/10.24432/C50K5N, 10 continuous features, 60,000-row sample (`random_state=0`) | 10 |

Each pool keeps the licence and citation requirements of its original source.
