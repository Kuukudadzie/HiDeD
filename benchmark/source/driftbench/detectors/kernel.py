"""
Multivariate two-sample baselines that see dependence change: MMD and energy distance.

Both share LHRD's machinery so that ONLY the test statistic differs:
  * robust standardisation with the reference median / IQR,
  * permutation null from reference-only splits (m = min(n, N/2) rows vs the rest),
    with the reference kernel / distance matrix computed once per reference,
  * the same CUSUM on -log p with the same ARL0-calibrated threshold,
  * the same reference renewal.
Localization: post-hoc per-feature Kolmogorov-Smirnov statistic on the alarm chunk
("detect with a multivariate test, then rank features"), the usual practice.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from ..compat import ks_cols
from scipy.spatial.distance import cdist

from .base import TwoSampleDetector
from .lhrd import cusum_threshold


class _PermCusum(TwoSampleDetector):
    name = "perm"

    def __init__(self, n_perm=500, k=2.5, arl0=200.0, rewarm=3, use_cusum=True, alpha_single=0.005):
        super().__init__(rewarm)
        self.B, self.k = n_perm, k
        self.use_cusum, self.alpha_single = use_cusum, alpha_single
        self.h = cusum_threshold(k, arl0, n_perm) if use_cusum else None

    # subclasses: _prep(R) -> state ; _stat(Zc) -> float ; _stat_split(a, b) -> float
    def _calibrate(self):
        R = self.ref
        self.med = np.median(R, 0)
        q75, q25 = np.percentile(R, [75, 25], axis=0)
        self.iqr = np.where(q75 - q25 > 1e-12, q75 - q25, R.std(0) + 1e-12)
        self.Z = (R - self.med) / self.iqr
        self._prep()
        self._null, self.S = {}, 0.0

    def _null_max(self, n):
        if n not in self._null:
            N = len(self.Z)
            m = min(n, N // 2)
            T = np.empty(self.B)
            for b in range(self.B):
                p = self.rng.permutation(N)
                T[b] = self._stat_split(p[:m], p[m:])
            self._null[n] = np.sort(T)
        return self._null[n]

    def _test(self, X):
        Zc = (X - self.med) / self.iqr
        T = self._stat(Zc)
        null = self._null_max(len(X))
        p = (1 + (len(null) - np.searchsorted(null, T, side="left"))) / (len(null) + 1)
        self.last_p = p
        if self.use_cusum:
            self.S = max(0.0, self.S - np.log(p) - self.k)
            alarm = self.S > self.h
        else:
            alarm = p < self.alpha_single
        if alarm:
            self.S = 0.0
        scores = ks_cols(self.ref, X)[0]      # post-hoc localization
        return alarm, np.nan_to_num(scores)


class MMDDetector(_PermCusum):
    """Unbiased MMD^2 with a Gaussian kernel, bandwidth = median heuristic on the reference."""
    name = "MMD"

    def _prep(self):
        D2 = cdist(self.Z, self.Z, "sqeuclidean")
        self.gamma = 1.0 / (np.median(D2[np.triu_indices_from(D2, 1)]) + 1e-12)
        self.Krr = np.exp(-self.gamma * D2)
        N = len(self.Z)
        self.sum_rr = (self.Krr.sum() - np.trace(self.Krr)) / (N * (N - 1))

    def _k(self, A, B):
        return np.exp(-self.gamma * cdist(A, B, "sqeuclidean"))

    def _stat(self, Zc):
        n = len(Zc)
        Kcc = self._k(Zc, Zc)
        cc = (Kcc.sum() - np.trace(Kcc)) / (n * (n - 1))
        return float(cc + self.sum_rr - 2 * self._k(self.Z, Zc).mean())

    def _stat_split(self, a, b):
        K = self.Krr
        Kaa, Kbb = K[np.ix_(a, a)], K[np.ix_(b, b)]
        m, r = len(a), len(b)
        return float((Kaa.sum() - m) / (m * (m - 1)) + (Kbb.sum() - r) / (r * (r - 1))
                     - 2 * K[np.ix_(a, b)].mean())


class EnergyDetector(_PermCusum):
    """Energy distance (Szekely-Rizzo) with Euclidean distances."""
    name = "Energy"

    def _prep(self):
        self.Drr = cdist(self.Z, self.Z)
        self.mean_rr = self.Drr.mean()

    def _stat(self, Zc):
        return float(2 * cdist(self.Z, Zc).mean() - cdist(Zc, Zc).mean() - self.mean_rr)

    def _stat_split(self, a, b):
        D = self.Drr
        return float(2 * D[np.ix_(a, b)].mean() - D[np.ix_(a, a)].mean() - D[np.ix_(b, b)].mean())
