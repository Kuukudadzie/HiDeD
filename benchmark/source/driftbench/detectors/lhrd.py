"""
LHRD -- Localizing Hadamard-Rank Drift Detector  (proposed method)

Design goals, each answering a weakness seen in the baseline benchmark:

  G1  Localize: say WHICH features drifted, not only that drift happened.
      (HRDD and error-rate detectors cannot; Evidently/KS can only for marginals.)
  G2  Catch joint (dependence) drift that leaves every marginal unchanged.
      (KS/Evidently/HDDDM work feature by feature and are blind to it.)
  G3  Catch spread/shape changes, not only mean shifts.
      (Mean-based tests such as HRDD's t-test are weak on variance drift.)
  G4  Control false alarms over MANY simultaneous tests, without Bonferroni's
      loss of power and without Evidently's uncorrected per-feature tests.
  G5  Accumulate weak evidence over chunks (gradual drift) while keeping a
      known in-control run length (ARL0), instead of a per-chunk ad-hoc threshold.

Algorithm (one chunk X against reference R):

  1. Robust standardisation with the reference median / IQR.
  2. Views V = d marginal features  +  for the P most correlated feature pairs
     (i, j) the two outputs of a 2x2 Hadamard rotation:
         u = (z_i + z_j)/sqrt2 ,   v = (z_i - z_j)/sqrt2.
     A change of corr(i, j) changes the spread of u and v even when both
     marginals are identical (G2). The 2x2 Hadamard block is the local,
     interpretable counterpart of HRDD's full Walsh-Hadamard mixing.
  3. For every view two rank statistics (distribution-free):
         location   : |2*AUC(view) - 1|                (Mann-Whitney effect size)
         dispersion : |2*AUC(|view - med_ref|) - 1|     (rank test on deviations, G3)
     view score s_v = max(location, dispersion); chunk statistic T = max_v s_v.
  4. Max-statistic permutation calibration on the reference (Westfall-Young
     style): the null distribution of T is estimated from B reference-vs-
     reference splits, giving an empirical p-value p_t over all 2*(d+2P)
     correlated tests (G4). Note: error control is proved only for an exact
     variant that recomputes the statistic for every split of R u X; this
     practical variant (reference-only splits, views fixed from R) was
     conservative in the size checks of run_review.py but has no guarantee.
     Implementation: reference ranks are computed once, so calibration costs
     O(N d^2 + d N log N + B n d); each chunk is scored by binary search in the
     sorted reference, O(d n log N) (see run_complexity.py).
  5. Page CUSUM on e_t = -log p_t (Exp(1) under H0):
         S_t = max(0, S_{t-1} + e_t - k),  alarm if S_t > h,
     with h found by simulation so that the ARL of INDEPENDENT UNIFORM p-values
     equals ARL0 (G5). The p-values of LHRD are dependent and super-uniform, so
     ARL0 is a tuning value, not the realised run length (see run_arl.py).
     The CUSUM is optional (use_cusum=False: single-chunk test at alpha).
     A strong drift (p_t ~ 1/B) alarms in a single chunk; weak drift accumulates.
  6. Localization: feature score = own marginal score + its shares of the pair
     evidence exceeding the marginal evidence, summed over all its pairs and
     split in proportion to the two marginal scores (so a pure
     marginal drift is credited to its feature, a pure dependence drift is
     shared by the pair). The attribute `joint_drift` (largest pair score >
     largest marginal score) is kept for compatibility only: run_review.py
     shows it does NOT separate dependence drift from marginal drift (it fires
     on most marginal shifts), and the paper does not use it.

  7. Reference renewal: after an alarm the alarm chunk (which straddles the
     change point) is discarded, the next `rewarm` chunks form the new
     reference and the null distribution is recalibrated on it.
     Option adaptive_rewarm=True slides the warm-up window until its newest
     chunk matches its oldest (KS, Bonferroni); it gave no clear gain on
     gradual strlearn streams and is off by default (kept as an ablation).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import stats

from .base import TwoSampleDetector


# --------------------------------------------------------------------------
# CUSUM threshold for a target in-control ARL (cached, simulated once)
# --------------------------------------------------------------------------
@lru_cache(maxsize=32)
def cusum_threshold(k: float, arl0: float, B: int, runs: int = 3000, seed: int = 12345) -> float:
    T = int(min(20 * arl0, 20000))
    rng = np.random.default_rng(seed)

    def arl(h):
        S, first = np.zeros(runs), np.full(runs, T, float)
        for t in range(T):
            e = -np.log(rng.integers(1, B + 2, size=runs) / (B + 1)) - k
            S = np.maximum(0.0, S + e)
            new = (S > h) & (first == T)
            first[new] = t + 1
            if (first < T).all():
                break
        return first.mean()

    lo, hi = 0.1, 12.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if arl(mid) < arl0:
            lo = mid
        else:
            hi = mid
    return hi


def _auc_sorted(sorted_ref: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUC of `cur` vs the reference, per column, with the reference
    columns sorted once at calibration:
        AUC_j = sum_x [ #(ref_j < x) + 0.5 #(ref_j == x) ] / (n N).
    Identical to the rank-sum formula (ties handled the same way) but costs
    O(n log N) per column instead of O((N+n) log(N+n))."""
    N, V = sorted_ref.shape
    out = np.empty(V)
    for j in range(V):
        c = sorted_ref[:, j]
        lo = np.searchsorted(c, cur[:, j], "left")
        hi = np.searchsorted(c, cur[:, j], "right")
        out[j] = (lo + 0.5 * (hi - lo)).sum()
    return out / (len(cur) * N)


class LHRD(TwoSampleDetector):
    name = "LHRD"

    def __init__(self, n_perm: int = 500, k: float = 2.5, arl0: float = 200.0,
                 max_pairs_factor: float = 3.0, use_pairs: bool = True,
                 use_dispersion: bool = True, use_cusum: bool = True,
                 alpha_single: float = 0.005, rewarm: int = 3, adaptive_rewarm: bool = False,
                 episode: int = 0, name: str | None = None):
        super().__init__(rewarm, adaptive_rewarm=adaptive_rewarm)
        # alarm episodes: an alarm raised within `episode` chunks of the previous
        # REPORTED alarm is treated as part of the same change (the reference is
        # still renewed, but no new alarm is reported). 0 = off.
        self.episode, self._t, self._last_reported = int(episode), -1, -10**9
        self.B, self.k, self.arl0 = n_perm, k, arl0
        self.max_pairs_factor = max_pairs_factor
        self.use_pairs, self.use_disp, self.use_cusum = use_pairs, use_dispersion, use_cusum
        self.alpha_single = alpha_single         # used only when use_cusum=False
        if name:
            self.name = name
        self.h = cusum_threshold(k, arl0, n_perm) if use_cusum else None
        self.joint_drift = False

    def update(self, X, y):
        self._t += 1
        alarm = super().update(X, y)
        if alarm and self.episode and self._t - self._last_reported <= self.episode:
            return False
        if alarm:
            self._last_reported = self._t
        return alarm

    # ---- views -------------------------------------------------------------
    def _choose_pairs(self, R):
        d = R.shape[1]
        if not self.use_pairs or d < 2:
            return np.zeros((0, 2), int)
        C = np.abs(np.corrcoef(R, rowvar=False))
        C = np.nan_to_num(C)
        iu = np.triu_indices(d, 1)
        order = np.argsort(-C[iu])
        P = min(len(order), int(self.max_pairs_factor * d))
        return np.column_stack([iu[0][order[:P]], iu[1][order[:P]]])

    def _views(self, X):
        Z = (X - self.med) / self.iqr
        if len(self.pairs) == 0:
            return Z
        a, b = Z[:, self.pairs[:, 0]], Z[:, self.pairs[:, 1]]
        return np.hstack([Z, (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)])

    def _scores(self, Vcur):
        s = np.abs(2 * _auc_sorted(self.sV, Vcur) - 1)
        if self.use_disp:
            s = np.maximum(s, np.abs(2 * _auc_sorted(self.sD, np.abs(Vcur - self.vmed)) - 1))
        return s

    # ---- calibration ---------------------------------------------------------
    def _calibrate(self):
        R = self.ref
        self.med = np.median(R, 0)
        q75, q25 = np.percentile(R, [75, 25], axis=0)
        self.iqr = np.where(q75 - q25 > 1e-12, q75 - q25, R.std(0) + 1e-12)
        self.pairs = self._choose_pairs(R)
        self.Vref = self._views(R)
        self.vmed = np.median(self.Vref, 0)
        self.Dref = np.abs(self.Vref - self.vmed)
        self.sV, self.sD = np.sort(self.Vref, 0), np.sort(self.Dref, 0)   # for O(n log N) tests
        self.rV = self.rD = None                                         # ranks, built lazily
        self._null = {}
        self.S = 0.0

    def _null_max(self, n):
        """Permutation null of the max statistic. Each permutation splits the
        reference into m and N-m rows; the pooled sample is always the whole
        reference, so its ranks are computed ONCE and every split costs only a
        rank-sum over m rows: O(V N log N + B m V) instead of O(B V N log N).
        Exactly the same null distribution as recomputing the ranks."""
        if n not in self._null:
            N = len(self.Vref)
            m = min(n, N // 2)
            if self.rV is None:
                self.rV = stats.rankdata(self.Vref, axis=0)
                self.rD = stats.rankdata(self.Dref, axis=0) if self.use_disp else None
            c0, den = m * (m + 1) / 2, m * (N - m)
            T = np.empty(self.B)
            for b in range(self.B):
                idx = self.rng.permutation(N)[:m]
                s = np.abs(2 * (self.rV[idx].sum(0) - c0) / den - 1)
                if self.use_disp:
                    s = np.maximum(s, np.abs(2 * (self.rD[idx].sum(0) - c0) / den - 1))
                T[b] = s.max()
            self._null[n] = np.sort(T)
        return self._null[n]

    # ---- test ----------------------------------------------------------------
    def _test(self, X):
        Vcur = self._views(X)
        s = self._scores(Vcur)
        T = s.max()
        null = self._null_max(len(X))
        p = (1 + (len(null) - np.searchsorted(null, T, side="left"))) / (len(null) + 1)
        self.last_p = p

        # localization
        d = X.shape[1]
        marg = s[:d]
        feat = marg.copy()
        self.joint_drift = False
        if len(self.pairs):
            P = len(self.pairs)
            pair_s = np.maximum(s[d:d + P], s[d + P:])
            excess = np.maximum(0.0, pair_s - np.maximum(marg[self.pairs[:, 0]], marg[self.pairs[:, 1]]))
            # a feature whose dependence on others broke appears in SEVERAL
            # pair views, so evidence is summed over its pairs (not maxed)
            for (i, j), ex in zip(self.pairs, excess):
                if ex <= 0:
                    continue
                wi = (marg[i] + 1e-3) / (marg[i] + marg[j] + 2e-3)
                feat[i] += wi * ex
                feat[j] += (1 - wi) * ex
            self.joint_drift = bool(pair_s.max() > marg.max())

        if self.use_cusum:
            self.S = max(0.0, self.S - np.log(p) - self.k)
            alarm = self.S > self.h
        else:
            alarm = p < self.alpha_single
        if alarm:
            self.S = 0.0
        return alarm, feat
