# Go/no-go test 2: LHRD combined with Spearman, Hoeffding's D and Chatterjee's coefficient

Written on 2026-11-28, before any data of this stage were generated. This is a new hypothesis, not a revision of test 1. The verdict of test 1 (NO-GO, `PROTOCOL_go_no_go.md`) stands. The code is in `run_go_no_go_2.py`, with its SHA-256 recorded in `work_go_no_go_2/protocol.json`. The criteria below decide the outcome.

## Question

In the earlier runs each statistic covered a different part of the alternatives:

| Statistic | Covered |
|---|---|
| LHRD | marginal changes (shift and scale) and the strong X-shape |
| Spearman-max | linear dependence changes (0.88 against 0.62 for LHRD) |
| Hoeffding's D on all pairs | U-shape, sine, and dependence appearing in pairs that are not monitored |

None covered periodic dependence. Chatterjee's coefficient ξ (Chatterjee 2021, JASA 116, 2009–2022) is reported in the literature to be sensitive to oscillating relations.

Hypothesis: a detector that combines the four parts, with a fixed false-alarm budget, detects U-shaped and periodic dependence changes. It also keeps LHRD's power on marginal changes and the X-shape, does at least as well as LHRD on linear changes, and beats the same combination without LHRD.

## Detector

**Parts and their share of the false-alarm budget** (weighted Bonferroni, total 0.01):

| part | statistic | budget |
|---|---|---|
| L | LHRD score (−log p), as in core.py | 0.004 |
| S | Spearman-max, as in core.py (monitored pairs) | 0.002 |
| D | Dmax: max over all pairs of \|D_chunk − D_ref\| / s (test 1) | 0.002 |
| Ξ | ξmax: max over all pairs of \|ξ_chunk − ξ_ref\| / s | 0.002 |

LHRD gets the largest share because its p-value has a resolution of 1/501.

**Chatterjee's coefficient.** For a pair, ξ_sym = max(ξ_n(a→b), ξ_n(b→a)), with ξ_n(x→y) = 1 − 3 Σ|r_{i+1} − r_i| / (n² − 1) (no ties).
- ξ_ref is the mean of ξ_sym over 50 random subsamples of 100 reference rows. This is the chunk size, so the small-sample bias of ξ_n is the same for the reference and the chunk.
- s is the standard deviation over the same subsamples, floored at half its median over pairs.

**Cutoffs.** Each part's cutoff is `empirical_cut` of its null scores at its budget, from a new calibration stage of 80 references × 40 null chunks per d.

**Candidates.**

| detector | parts | role |
|---|---|---|
| LHRD+S+D+Ξ | L, S, D, Ξ | primary |
| LHRDm+S+D+Ξ | LHRD-no-pairs instead of L | secondary: are LHRD's pair views needed? |
| KS+S+D+Ξ | KS-max instead of L | the baseline to beat, with no LHRD |

The detector alarms if any part exceeds its cutoff. The pair ranking comes from the part with the largest score/cutoff ratio. The L part uses LHRD's raw pair ranking, S the Spearman pair scores, and D and Ξ their z over all pairs.

## Design

The same framework as the extension and test 1: core.py, Scorer, synthetic_cov, a reference of 300 rows, chunks of 100, and d = 20, 40, 80. The original methods keep their frozen cutoffs.

| stage | seeds | content |
|---|---|---|
| calibration | 2620000 + rep | 80 references × 40 null chunks per d |
| validation | 2720000 + rep | 60 references × 40 null chunks per d |
| test, Part A | 2820000 + rep | 160 references per d; the same 32 cases as before |
| test, Part B | 2920000 + rep (U), 3020000 + rep (cos) | 160 references per d |

## Criteria for the primary candidate

Detection is pooled over d. Tests use the original study's `paired` sign-flip test over seeds with Holm correction.

- **C1, calibration:** validation null rate ≤ 0.015 at every d.
- **C2, nonlinear:**
  - detection ≥ 0.50 for each of nl-u-monitored, nl-cos2-monitored and nl-cos3-monitored; and
  - primary − LHRD > 0 with p_Holm < 0.05 for each (family of 3).
- **C3, linear dependence:** mean detection over {drop-one, reverse-one, drop-two-disjoint, drop-two-overlap, new-monitored} ≥ that of LHRD − 0.05.
- **C4, marginal:** mean detection over {marginal-one, marginal-shared, scale-one} ≥ that of LHRD − 0.05.
- **C5, X-shape:** detection on nonlinear-monitored ≥ that of LHRD − 0.10.
- **C6, LHRD is needed:** the mean over all 32 Part A cases of primary − KS+S+D+Ξ > 0, with a one-sided sign-flip p < 0.05 on the per-seed means.

**GO** if C1 to C6 all hold; otherwise **NO-GO**. All other results are reported whatever the outcome.

## Known limitation, stated in advance

Even with GO, the detector is a combination of known statistics around LHRD. Whether that is novel enough for a detector paper has to be decided separately, with Prof. Porwik. A GO answers only whether the combination works.
