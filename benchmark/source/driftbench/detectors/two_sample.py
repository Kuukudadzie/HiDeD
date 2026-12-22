"""Reference-vs-chunk (two-sample) detectors that localize per feature."""
from __future__ import annotations

import re
import warnings

import numpy as np
from scipy import stats
from ..compat import ks_cols

from .base import TwoSampleDetector


def _auc_per_feature(ref: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUC for every feature at once (rank based, tie aware)."""
    n1, n2 = len(cur), len(ref)
    ranks = stats.rankdata(np.vstack([cur, ref]), axis=0)
    r1 = ranks[:n1].sum(0)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n2)


class FeatureRankDetector(TwoSampleDetector):
    """Simple per-feature rank-effect baseline. It is not FRDD and the paper does not use it.

    Per feature, computes the rank-based effect size |2*AUC - 1| between the
    reference and the current chunk (0 = identical, 1 = fully separated).
    The alarm threshold is calibrated on the reference itself: the (1-alpha)
    quantile of the maximum effect size over `n_boot` reference-vs-reference
    splits, so the false-alarm rate is controlled without distribution
    assumptions. Localization = features ranked by effect size.
    """
    name = "FeatRank(stub)"

    def __init__(self, alpha: float = 0.01, n_boot: int = 300, rewarm: int = 3):
        super().__init__(rewarm)
        self.alpha, self.n_boot = alpha, n_boot
        self._thr = {}

    def _calibrate(self):
        self._thr = {}

    def _threshold(self, n: int) -> float:
        if n not in self._thr:
            N = len(self.ref)
            m = min(n, N // 2)
            null = np.empty(self.n_boot)
            for b in range(self.n_boot):
                p = self.rng.permutation(N)
                null[b] = np.max(np.abs(2 * _auc_per_feature(self.ref[p[m:]], self.ref[p[:m]]) - 1))
            self._thr[n] = float(np.quantile(null, 1 - self.alpha))
        return self._thr[n]

    def _test(self, X):
        eff = np.abs(2 * _auc_per_feature(self.ref, X) - 1)
        return eff.max() > self._threshold(len(X)), eff


class KSBonferroni(TwoSampleDetector):
    """Per-feature Kolmogorov-Smirnov tests with Bonferroni correction.
    This is the core logic behind Deepchecks' / TFDV's numeric drift checks
    and Evidently's default for small samples."""
    name = "KS-Bonf"

    def __init__(self, alpha: float = 0.05, rewarm: int = 3):
        super().__init__(rewarm)
        self.alpha = alpha

    def _test(self, X):
        p = ks_cols(self.ref, X)[1]
        return p.min() < self.alpha / X.shape[1], -np.log10(np.maximum(p, 1e-300))


class EvidentlyDetector(TwoSampleDetector):
    """Evidently AI (>=0.7) DataDriftPreset, used as practitioners use it.

    Dataset-level drift is declared when the share of drifted columns
    >= drift_share (Evidently's default is 0.5). Per-column test results are
    used for localization. Slow (~1 s per chunk); enable with --with-evidently.
    """

    def __init__(self, drift_share: float = 0.5, rewarm: int = 3, label: str = "default"):
        super().__init__(rewarm)
        self.drift_share = drift_share
        self.name = f"Evidently({label})"
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        import pandas as pd
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
        self._pd, self._DD, self._DS, self._Report, self._Preset = pd, DataDefinition, Dataset, Report, DataDriftPreset

    def _test(self, X):
        d = X.shape[1]
        cols = [f"f{i}" for i in range(d)]
        dd = self._DD(numerical_columns=cols)
        ref = self._DS.from_pandas(self._pd.DataFrame(self.ref, columns=cols), data_definition=dd)
        cur = self._DS.from_pandas(self._pd.DataFrame(X, columns=cols), data_definition=dd)
        snap = self._Report([self._Preset(drift_share=self.drift_share)]).run(cur, ref).dict()
        scores, drifted = np.zeros(d), 0
        for m in snap["metrics"]:
            name, val = m["metric_name"], m["value"]
            if name.startswith("DriftedColumnsCount"):
                drifted = val["count"]
            elif name.startswith("ValueDrift"):
                i = int(re.search(r"column=f(\d+)", name).group(1))
                if "p_value" in name:
                    scores[i] = -np.log10(max(float(val), 1e-300))
                else:                     # distance-based methods: larger = more drift
                    scores[i] = float(val)
        return drifted / d >= self.drift_share, scores
