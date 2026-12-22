# Calendar transitions in mobility records (supplementary)

This study was part of an earlier, longer draft. The ICCS version does not report it; it is kept here with its checks.

## Data

| file | source | licence |
|---|---|---|
| `bike.csv` | `hour.csv` of H. Fanaee-T, *Bike Sharing*, UCI Machine Learning Repository, https://doi.org/10.24432/C5W894 (17,379 hourly records) | CC BY 4.0 |
| `taxi.csv` | `nyc_taxi.csv` of the Numenta Anomaly Benchmark (NAB), https://github.com/numenta/NAB, 10,320 half-hourly passenger counts; raw data from the NYC Taxi and Limousine Commission | NAB repository: AGPL-3.0 |

`taxi.csv` is not stored here. Download it with `python ../data/fetch_data.py taxi`, which checks its SHA-256 against
the copy used for the paper.

## Reproduce

```
python study.py      # daily.csv, results.csv, profiles.png; prints the Fourier shares
python paired.py     # paired.csv
python plot_daily.py # fig_daily.pdf (Fig. 4 of the earlier draft)
```
The order of the series matters for the random-number generator, so run `study.py` as a whole. `../verify_all.py`
runs both scripts on a temporary copy and checks the values reported in the earlier draft (Table 4 and its text).

## Procedure

Complete Monday–Sunday weeks in recorded order (file clock), no imputation, holidays kept. The first third of the weeks
(rounded down) is used for calibration: 23 of 70 bicycle weeks, 9 of 29 taxi weeks. In every week Monday–Wednesday is the
reference and each later day is a separate chunk (n = 24 or 48, N = 3n). Thursday and Friday are controls, Saturday and
Sunday positives. The weekend is a calendar label, not an annotated fault. Hour of day is a feature derived from the time
stamp; the Casual–Registered series uses the two counts instead. The four bicycle series share observations.

Single-pair implementation of the detector: 500 splits for L with the +1 correction, 50 resamples for the other scales,
row order kept in subsamples. Cutoffs at upper quantiles 1 − 0.1·w on the calibration Thursday–Friday days. With so few
calibration days the quantile is often the maximum, and temporal dependence limits the meaning of random splits. MMD and
energy distance use features scaled by the reference IQR (V-statistics). Sequential reference renewal and the paper's
target false-alarm rate are not part of this study.

`results.csv`: threshold of each detector at no more than 10% control alarms (ties possible), and the expected number of
hits when half of the days are selected. `paired.csv`: the comparison at an equal number of Thursday–Friday alarms for
every method except L (which saturates). These thresholds are chosen retrospectively on the test controls and serve
only the ROC comparison. TP counts Saturdays and Sundays; `Saturday_TP` counts Saturdays only. Percentile intervals for
the AUC difference use 5,000 joint bootstrap draws of weeks with replacement, with calibration fixed, no correction for
multiple comparisons and no allowance for dependence between weeks. The results are exploratory. In the CSVs the full
detector is called `LHRD-Dep` (= HiDeD).

**Fourier shares.** `study.py` prints, for the held-out weeks, the share of each of the first three harmonics in the
non-constant power (rFFT, DC removed) of the mean daily profile. For total rentals the second harmonic falls from 33.6%
(Monday–Wednesday) to 6.0% (Saturday–Sunday). This is an analogy to a periodic change; marginals and correlations are
not guaranteed to stay fixed.
