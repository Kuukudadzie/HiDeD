# 31 component subsets: the separate simulation in Section 6.3

This is a separate experiment from the eight-configuration comparison over 21 classes (Table 2 and the coverage
analysis, in `../benchmark`). It uses an **independent implementation of the five components in C#**
(`multi/experiment.cs`) and a different background, described below.

## Reproduce

The 1,500 simulation outputs `multi/r{d}_{id}.csv` and the 90 timing logs are stored in `multi/simulation_outputs.zip` and `multi/timing_outputs.zip`; run `python ../unpack_data.py` once to unpack them.

```
python multi/analysis.py     # ranking.csv, cases.csv, cutoffs.csv, shapley.csv, *_boot.npy (from the stored r*.csv)
python multi/show.py         # position.csv and comparison.png
```
Full re-simulation (PowerShell 7 with .NET): `./run.ps1` from this folder, which compiles `multi/experiment.cs` and uses
the normal-quantile table `multi/quantile.bin`. It rewrites the 1,500 files `multi/r{d}_{id}.csv`.
Single-thread timings: `./multi/bench.ps1` and `./multi/benchS.ps1`, then `python multi/verify.py` and
`python multi/verifyS.py`. `bench.csv`: 3 = L ξ H, 4 = L S ξ H, 5 = all five; `benchS.csv`: 4 = L D ξ H, 5 = all five;
medians over five references after a warm-up, 20 windows each. The timing covers the component computations only.

`../verify_all.py` runs `multi/analysis.py` on a temporary copy and checks every value printed in Section 6.3.

## Design

Reference–window comparisons without renewal, delay or event matching. N = 300, n = 100. 500 references for each of
d = 20, 40, 80. References 0–99 are used only for calibration (60 unchanged windows each); 100–299 for validation and
300–499 for testing, each with 10 unchanged windows and one window for each of 53 alternatives. All alternatives of a
reference share the background of its first window and the reference itself, so results within a reference are
dependent. This gives 31,800 changed and 6,000 unchanged test windows. All 31 configurations use the same statistics.

Background: the Gaussian block on features 0–2 (correlations 0.6, 0.6, 0.36) and three pairs with correlation 0.6, as in
the paper, **plus** four disjoint pairs among features 9–16 holding two U and two P2 relations of strength 0.95. For each
relation one pair is among the 3d largest absolute reference Pearson correlations (m) and the other is not (u); wrongly
assigned reference pairs were redrawn. Among the independent features from index 17 both kinds of pair were required and
one of each was drawn at random. No selection was applied to unchanged windows. The sample is therefore conditional and
deliberately enriched with hard cases; the same rules were used in calibration.

Generator: normal quantiles interpolated on a 10⁻⁶ grid with tails cut at 10⁻¹², so the marginals are a numerical
approximation. U, P2, P3: c × Φ⁻¹(|2·frac(rU) − 1|) plus independent normal noise with SD √(1 − c²). Uinv reverses the sign
of the systematic part. X uses an equiprobable sign and correlation ±c. Numbers 60, 80, 95 in case names are 100c.
loss = independence, weak = drop to 0.60, flip = reflection, replace = U→P2 or P2→P3, linear = new correlation 0.60,
shift = +0.5, scale = ×1.5, mixture = correlations 0.96 and −0.48 mixed 1:2 (zero population correlation),
multiple = U, P2 and X at strength 0.80 at once.

Components: D and ξ on all pairs; D via bitwise intersections of lower-rank sets; H on a 4 × 4 grid with 50 subsamples
and the scale floor at half the median. L uses 500 splits with the median of the whole reference as a common centre for
the deviations (this allows rank caching); ties in the deviations are ordered by the sort. Discrete tail of L with the +1
correction. Weights 0.40 and 4 × 0.15, renormalised within each subset. Upper quantiles, then a maximum threshold per
configuration and dimension; at the threshold a fractional share is used instead of a random draw. `fixed`: thresholds
frozen after calibration. `matched`: multiplier matched on the negative windows of the evaluated sample, for ROC
comparison only.

## Measures

For sensitivity r and false-alarm rate f the window score is 2r/(1 + r + f) (equal class shares). It is averaged over
dimensions and cases within each of 14 families, then over families with equal weight. The paired test comparison of
the selected subset with all five components uses 2,000 reference resamples stratified by dimension, with calibration
fixed (`test_boot.npy`; masks 1–31 in order, bits from the lowest: L S D ξ H). The intervals do not include
re-calibration uncertainty or multiple comparisons across the table; the other comparisons are exploratory.
`shapley.csv` gives exact values for the 31 subsets and the empty set (F1 = 0); they include the effect of re-calibration.
