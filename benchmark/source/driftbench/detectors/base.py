"""
Common detector interface (chunk-wise protocol).

Every detector:
  fit(X_ref, y_ref, seed)     -- called once with a clean reference block
  update(X, y) -> bool        -- called once per chunk; True = drift alarm
  feature_scores              -- after update(): array (d,), higher = more drifted,
                                 or None if the detector cannot localize.

Labels y are always passed; unsupervised detectors simply ignore them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class Detector:
    name: str = "base"
    supervised: bool = False      # uses labels after fit()
    localizes: bool = False       # provides per-feature scores

    def __init__(self):
        self.feature_scores: Optional[np.ndarray] = None

    def fit(self, X_ref: np.ndarray, y_ref: np.ndarray, seed: int = 0) -> None:
        raise NotImplementedError

    def update(self, X: np.ndarray, y: np.ndarray) -> bool:
        raise NotImplementedError


class RandomBaseline(Detector):
    """Chance-level reference: alarms with probability p in every chunk.
    Any detector whose F1 is not clearly above this is detecting by luck
    (alarms that happen to fall inside a tolerance window)."""
    name = "Random(p=.05)"

    def __init__(self, p: float = 0.05):
        super().__init__()
        self.p = p

    def fit(self, X_ref, y_ref, seed=0):
        self.rng = np.random.default_rng(10_000 + seed)

    def update(self, X, y):
        return bool(self.rng.random() < self.p)


class TwoSampleDetector(Detector):
    """Reference-vs-chunk detectors with a shared reset policy.

    After an alarm, the next `rewarm` chunks (excluding the alarm chunk) are
    collected as the new reference; no alarms are raised during that warm-up. The same policy
    is used for every two-sample method so they are compared fairly.
    """
    localizes = True

    def __init__(self, rewarm: int = 3, adaptive_rewarm: bool = False, max_rewarm: int = 12,
                 stable_alpha: float = 0.05):
        super().__init__()
        self.rewarm = rewarm
        self.adaptive_rewarm, self.max_rewarm, self.stable_alpha = adaptive_rewarm, max_rewarm, stable_alpha
        self._waited = 0
        self._buffer = []
        self._warming = False
        self.ref = None

    def fit(self, X_ref, y_ref, seed=0):
        self.rng = np.random.default_rng(seed)
        self._set_reference(np.asarray(X_ref, float))

    def _set_reference(self, X_ref: np.ndarray) -> None:
        self.ref = X_ref
        self._calibrate()

    def _stable(self) -> bool:
        """Stabilization check for adaptive reference renewal: is the newest
        warm-up chunk indistinguishable from the oldest one in the window?
        (per-feature KS, Bonferroni at stable_alpha)."""
        from ..compat import ks_cols
        # newest vs OLDEST chunk of the window: a trend (gradual transition)
        # shows up as a difference across the window span
        new, old = self._buffer[-1], self._buffer[0]
        p = ks_cols(old, new)[1]
        return bool(np.nanmin(p) >= self.stable_alpha / new.shape[1])

    def _calibrate(self) -> None:          # optional hook
        pass

    def _test(self, X: np.ndarray):        # -> (alarm: bool, scores: array)
        raise NotImplementedError

    def update(self, X, y):
        X = np.asarray(X, float)
        if self._warming:
            self._buffer.append(X)
            self._waited += 1
            self.feature_scores = None
            if len(self._buffer) >= self.rewarm:
                if self.adaptive_rewarm and self._waited < self.max_rewarm and not self._stable():
                    self._buffer.pop(0)          # transition still ongoing: slide the window
                    return False
                self._set_reference(np.vstack(self._buffer))
                self._buffer, self._warming, self._waited = [], False, 0
            return False
        alarm, self.feature_scores = self._test(X)
        if alarm:
            # The alarm chunk usually straddles the change point (part old,
            # part new concept), so it is NOT used for the new reference;
            # including it caused systematic re-alarms ~rewarm chunks later.
            self._warming, self._buffer, self._waited = True, [], 0
        return bool(alarm)
