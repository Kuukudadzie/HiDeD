"""Detectors from the literature: HRDD, HDDDM, MD3, ADWIN, DDM, EDDM."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.linalg import hadamard
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .base import Detector


# --------------------------------------------------------------------------
# HRDD -- ported unchanged in logic from github.com/ZSKPP/HRDD (Ver_3.py,
# class HRDD_Walsh). Only the fit/update wrapper is new.
# --------------------------------------------------------------------------
class HRDD(Detector):
    name = "HRDD"

    def __init__(self, alpha=0.07, theta=0.19, r=12, s=50):
        super().__init__()
        self.alpha, self.theta, self.r, self.s = float(alpha), float(theta), int(r), int(s)

    def fit(self, X_ref, y_ref, seed=0):
        d = X_ref.shape[1]
        self.input_dim = d
        self.rng = np.random.default_rng(seed)
        nxt = 1 << (d - 1).bit_length()
        H = hadamard(nxt).astype(float) / np.sqrt(nxt)
        self.W = H[:d, :d]
        self.scaler = StandardScaler().fit(X_ref)          # fitted once, then fixed
        self.t_crit = stats.t.ppf(1 - self.alpha / 2, 2 * self.s - 2)
        self.C = self._forward(X_ref)

    def _forward(self, X):
        return np.maximum(0.0, self.scaler.transform(np.asarray(X, float)) @ self.W)

    def update(self, X, y):
        c = self._forward(X)
        alarm = False
        s_eff = min(self.s, c.shape[0], self.C.shape[0])
        if s_eff >= 2:
            cc = c[self.rng.integers(0, c.shape[0], size=(self.r, s_eff)), :]
            pc = self.C[self.rng.integers(0, self.C.shape[0], size=(self.r, s_eff)), :]
            vp = (np.var(cc, axis=1, ddof=1) + np.var(pc, axis=1, ddof=1)) / 2.0
            t = np.abs(pc.mean(1) - cc.mean(1)) / np.sqrt(vp * (2.0 / s_eff) + 1e-12)
            if np.sum(t > self.t_crit) > self.theta * self.input_dim * self.r:
                alarm = True
        self.C = c if alarm else np.vstack((self.C, c))
        return alarm


# --------------------------------------------------------------------------
# HDDDM -- Ditzler & Polikar (2011), Hellinger distance drift detection.
# --------------------------------------------------------------------------
class HDDDM(Detector):
    name = "HDDDM"
    localizes = True

    def __init__(self, alpha: float = 0.05):
        super().__init__()
        self.alpha = alpha

    def fit(self, X_ref, y_ref, seed=0):
        self.ref = np.asarray(X_ref, float)
        self._reset_stats()

    def _reset_stats(self):
        self.prev_delta, self.eps = None, []

    @staticmethod
    def _hellinger(P, Q):
        d = P.shape[1]
        b = max(2, int(np.floor(np.sqrt(len(Q)))))
        h = np.empty(d)
        for f in range(d):
            lo, hi = min(P[:, f].min(), Q[:, f].min()), max(P[:, f].max(), Q[:, f].max())
            edges = np.linspace(lo, hi + 1e-12, b + 1)
            p = np.histogram(P[:, f], edges)[0] / len(P)
            q = np.histogram(Q[:, f], edges)[0] / len(Q)
            h[f] = np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))
        return h

    def update(self, X, y):
        X = np.asarray(X, float)
        h = self._hellinger(self.ref, X)
        self.feature_scores = h
        delta = h.mean()
        alarm = False
        if self.prev_delta is not None:
            e = abs(delta - self.prev_delta)
            if len(self.eps) >= 2:
                n = len(self.eps)
                thr = np.mean(self.eps) + stats.t.ppf(1 - self.alpha / 2, n - 1) * np.std(self.eps, ddof=1) / np.sqrt(n)
                alarm = e > thr
            self.eps.append(e)
        self.prev_delta = delta
        if alarm:
            self.ref = X
            self._reset_stats()
        else:
            self.ref = np.vstack([self.ref, X])
        return bool(alarm)


# --------------------------------------------------------------------------
# MD3 -- Sethi & Kantardzic (2015), Margin Density Drift Detection.
# Unlabeled margin-density monitoring + label-based confirmation, so it
# only fires on drift that actually hurts the classifier.
# --------------------------------------------------------------------------
class MD3(Detector):
    name = "MD3"
    supervised = True

    def __init__(self, theta: float = 2.0, folds: int = 5):
        super().__init__()
        self.theta, self.folds = theta, folds

    def fit(self, X_ref, y_ref, seed=0):
        self.seed = seed
        self._train(np.asarray(X_ref, float), np.asarray(y_ref))

    def _md(self, X):
        return float(np.mean(np.abs(self.clf.decision_function(self.sc.transform(X))) <= 1))

    def _train(self, X, y):
        mds, accs = [], []
        k = max(2, min(self.folds, np.bincount(y).min()))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=self.seed).split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LinearSVC(dual=False).fit(sc.transform(X[tr]), y[tr])
            z = clf.decision_function(sc.transform(X[te]))
            mds.append(np.mean(np.abs(z) <= 1))
            accs.append(np.mean(clf.predict(sc.transform(X[te])) == y[te]))
        self.md_ref, self.sd_md = np.mean(mds), np.std(mds) + 1e-6
        self.acc_ref, self.sd_acc = np.mean(accs), np.std(accs) + 1e-6
        self.sc = StandardScaler().fit(X)
        self.clf = LinearSVC(dual=False).fit(self.sc.transform(X), y)

    def update(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        if abs(self._md(X) - self.md_ref) <= self.theta * self.sd_md:
            return False
        acc = np.mean(self.clf.predict(self.sc.transform(X)) == y)
        if self.acc_ref - acc > self.theta * self.sd_acc and len(np.unique(y)) > 1:
            self._train(X, y)
            return True
        return False


# --------------------------------------------------------------------------
# Error-rate detectors (River) on a test-then-train Gaussian Naive Bayes,
# the same base-learner protocol as the HRDD experiments.
# --------------------------------------------------------------------------
class RiverErrorDetector(Detector):
    supervised = True

    def __init__(self, kind: str = "ADWIN"):
        super().__init__()
        self.kind = kind
        self.name = kind

    def _make(self):
        # works with old (< 0.15: DDM/EDDM in river.drift) and new (river.drift.binary) River
        from river import drift
        try:
            from river.drift import binary
        except ImportError:
            binary = drift
        return {"ADWIN": lambda: drift.ADWIN(delta=0.002),
                "DDM": binary.DDM, "EDDM": binary.EDDM}[self.kind]()

    def _step(self, err):
        """Feed one error indicator; return True on drift (old and new River APIs)."""
        out = self.det.update(err)
        if hasattr(self.det, "drift_detected"):
            return bool(self.det.drift_detected)
        if isinstance(out, tuple):                 # River < 0.15: (in_drift, in_warning)
            return bool(out[0])
        return bool(getattr(self.det, "change_detected", False))

    def fit(self, X_ref, y_ref, seed=0):
        from river import naive_bayes
        self.clf = naive_bayes.GaussianNB()
        self.keys = [f"f{j}" for j in range(X_ref.shape[1])]
        for x, yy in zip(X_ref, y_ref):
            self.clf.learn_one(dict(zip(self.keys, x)), int(yy))
        self.det = self._make()

    def update(self, X, y):
        alarm = False
        for x, yy in zip(np.asarray(X, float), np.asarray(y)):
            xd = dict(zip(self.keys, x))
            pred = self.clf.predict_one(xd)
            if self._step(int(pred != int(yy))):
                alarm = True
            self.clf.learn_one(xd, int(yy))
        return alarm
