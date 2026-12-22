# Motion recordings (Daily and Sports Activities): Table 3 and Fig. 3

Data: B. Barshan and K. Altun, *Daily and Sports Activities*, UCI Machine Learning Repository,
https://doi.org/10.24432/C5C59F, licence CC BY 4.0. Introductory paper: K. Altun, B. Barshan, O. Tunçel (2010),
Pattern Recognition 43(10):3605–3620, https://doi.org/10.1016/j.patcog.2010.04.019.

`U1.npy`, `U2.npy`, `X1.npy`, `X2.npy` (and the `.csv` copies) hold the selected channels cut from the original
recordings, indexed person × activity × segment × sample × channel. They are derived from the CC BY 4.0 data above.
The raw archive is not stored here; `python ../data/fetch_data.py dsads` downloads it.

## Reproduce

```
python screen.py  ../data/DSADS_UCI.zip    # pair screening on participants 1-4 (needs the raw archive)
python measure.py ../data/DSADS_UCI.zip    # cuts U1, U2, X1, X2 from the raw archive
python report.py                           # results.csv, shape.csv, scores.csv (needs only the stored windows)
python within.py                           # within.csv, within_windows.csv (also re-runs report.py)
python plot_fig3.py                        # DSAD_U_X.pdf (Fig. 3 of the ICCS version)
python plot.py                             # DSADS_U_X.pdf (earlier three-row version with the walking record; supplementary)
```
The last three steps need only the files in this folder. `../verify_all.py` runs them on a temporary copy and checks
every value printed in Table 3 and Section 7.

## Procedure

**Exploratory pair search (participants 1–4 only, no detector scores).** 990 channel pairs, both directions for U, 19
activities. In every five-second window: r = Spearman correlation, u = corr(|R_x − 63|, R_y), x = corr(|R_x − 63|, |R_y − 63|),
with R the within-window midranks. Inverted U was searched as well. U score: |mean u| − 0.7·mean|r|. X score:
mean x − 0.7·mean|r| − 0.4·mean(|u| summed over both directions). Combined over persons as mean − 0.5·SD. The choice of
reference activity was exploratory. A stricter penalty (1.6 for |r|, 0.45 for |u| in X) was also checked. The selection
was frozen before participants 5–8 were evaluated.

**Selected cases.** U1 stepper vs cross trainer, channels 43, 15 (left-leg magnetometer x, right-arm gyroscope z).
U2 treadmill flat vs inclined, 35, 1. X1 running vs jumping, 38, 41. X2 treadmill flat vs walking in the field, 34, 35.
The labels U and X are hypotheses. X1 shows no convincing X; in X2 the X shape comes from pooling different stretches.
The ICCS version reports U1 (Table 3, Fig. 3). The walking record of X2 is a supplementary analysis.

**Detector run.** `det.py` is a single-pair implementation of the detector without reference renewal: 500 splits for L,
50 resamples for the scales. For each pair and preprocessing option, cutoffs are calibrated on all 228 control windows
of participants 1–4, at upper quantiles 1 − 0.1·w (w = 0.40 for L, 0.15 for the others). Every method alarms above the
upper 0.90 quantile of its calibration score; the same threshold is used for participants 5–8 (so 10% is not
guaranteed on new people). Each test person's reference is the first 15 s (three windows) of the reference activity,
followed by 57 control windows and 57 windows of the other activity (windows 4–60). Windows are dependent and there are
four test persons: this measures discrimination between regimes, not delay, and it is no evidence that marginals are
preserved.

**Columns.** `results.csv`: mean AUC over persons, individual AUCs, TP and FP. `raw` = original measurements (the
reference-based scaling inside the detector is kept). `rank` = every channel of every method replaced by its average
rank / 126 within each window, also separately in each of the three reference windows; ties kept. The AUC of KS near
0.5 in this mode follows from the transformation. `shape.csv`: geometry and marginal-change diagnostics (column U is the
mean Q_U). `scores.csv`: detector scores. In the CSVs the full detector is called `LHRD-Dep` (= HiDeD).

**Walking (within.csv, within_windows.csv).** Continuous walking only (activity A9 in the code). Exploratory split at the
midpoint, chosen after looking at the data. Reference = windows 1–3; calibration on windows 4–24 of participants 1–4;
participants 5–8 compare windows 4–30 with 31–60. TP = alarm in the second half, FP = alarm in the first half; there is
no external change label. After ranking, participants 7 and 8 give 30 alarms in 30 second-half windows each, but also 6
and 9 in the 27 earlier windows. Participants 5 and 6 do not change sign and still produce many alarms. This is not
evidence of reliable X detection.

`pre.py` is an exploratory helper used after `screen.py`; it is not needed for the paper's numbers.
