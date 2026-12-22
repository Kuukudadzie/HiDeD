"""
Controlled drift injection for chunk-wise streams.

Adapted and extended from the drift generators in
candice-fraisse/octo_workshop_drift (drift.py). Main differences:
  * every injected drift carries ground truth: the chunk where it starts
    and the exact set of features that changed (needed for localization);
  * abrupt, gradual and recurrent temporal patterns are supported;
  * "real" concept drift changes P(y|X) while leaving P(X) untouched.

A stream is built by bootstrap-sampling chunks from a pool dataset
(as in the original workshop) and transforming them according to the
scenario.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Scenario definition
# --------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    drift_type: str = "abrupt"     # 'none' | 'abrupt' | 'gradual' | 'recurrent'
    kind: str = "virtual"          # 'virtual' (P(X) changes) | 'real' (P(y|X) changes)
    action: str = "shift"          # virtual: 'shift' | 'scale' | 'normal' ; real: 'relabel'
    magnitude: float = 1.0         # shift: in feature std units; scale: variance factor on spread
    n_drifted_features: int = 1
    n_chunks: int = 60
    chunk_size: int = 100
    n_ref_chunks: int = 5          # clean reference chunks given to detectors before the stream
    drift_points: Tuple[int, ...] = (20, 40)
    gradual_width: int = 8         # chunks to go from 0% to 100% drifted samples
    recurrent_length: int = 8      # chunks a recurrent drift stays active before reverting


@dataclass
class DriftEvent:
    t: int                         # chunk index where the change starts
    features: List[int]            # indices of drifted features ([] for real drift)
    label: str                     # 'on' | 'off' (recurrent revert) | 'gradual'


@dataclass
class Stream:
    X_ref: np.ndarray
    y_ref: np.ndarray
    chunks: List[Tuple[np.ndarray, np.ndarray]]
    events: List[DriftEvent]
    feature_names: List[str]
    scenario: Scenario
    seed: int


# --------------------------------------------------------------------------
# Transformations (vectorised versions of the workshop generators)
# --------------------------------------------------------------------------
def _apply_virtual(X: np.ndarray, rows: np.ndarray, feats: List[int], action: str,
                   magnitude: float, mu: np.ndarray, sd: np.ndarray,
                   rng: np.random.Generator) -> None:
    if not rows.any():
        return
    if action == "corr":
        # dependence drift: shuffle the partner feature among the affected rows.
        # Every marginal distribution stays exactly the same, only the joint
        # distribution of the pair (feats[0], feats[1]) changes.
        X[rows, feats[1]] = rng.permutation(X[rows, feats[1]])
        return
    for f in feats:
        col = X[rows, f]
        if action == "shift":          # ~ drift_generator_univariate_increase
            X[rows, f] = col + magnitude * sd[f]
        elif action == "scale":        # spread change, mean preserved
            X[rows, f] = mu[f] + (col - mu[f]) * magnitude
        elif action == "normal":       # ~ change_to_normal: same mean/std, new shape
            X[rows, f] = rng.normal(mu[f], sd[f], size=rows.sum())
        else:
            raise ValueError(f"unknown virtual action {action}")


def _apply_real(X: np.ndarray, y: np.ndarray, rows: np.ndarray, feat: int,
                median: float) -> None:
    """~ drift_generator_concept_drift: flip labels where feature > median.
    P(X) is unchanged, only the decision boundary moves."""
    region = rows & (X[:, feat] > median)
    y[region] = 1 - y[region]


def _intensity(scn: Scenario, ev_start: int, t: int) -> float:
    """Fraction of samples in chunk t affected by an event starting at ev_start."""
    if t < ev_start:
        return 0.0
    if scn.drift_type == "abrupt":
        return 1.0
    if scn.drift_type == "gradual":
        return min(1.0, (t - ev_start + 1) / scn.gradual_width)
    if scn.drift_type == "recurrent":
        return 1.0 if t < ev_start + scn.recurrent_length else 0.0
    return 0.0


# --------------------------------------------------------------------------
# Stream generation
# --------------------------------------------------------------------------
def make_stream(data: pd.DataFrame, label_col: str, scn: Scenario, seed: int) -> Stream:
    rng = np.random.default_rng(seed)
    feats = [c for c in data.columns if c != label_col]
    Xpool = data[feats].to_numpy(dtype=float)
    ypool = data[label_col].to_numpy().astype(int)
    d = Xpool.shape[1]
    mu, sd = Xpool.mean(0), Xpool.std(0) + 1e-12
    med = np.median(Xpool, 0)

    def draw(n):
        idx = rng.integers(0, len(Xpool), size=n)
        return Xpool[idx].copy(), ypool[idx].copy()

    X_ref, y_ref = draw(scn.n_ref_chunks * scn.chunk_size)

    # choose disjoint drifted feature sets for each drift point
    events: List[DriftEvent] = []
    feat_sets: List[List[int]] = []
    if scn.drift_type != "none":
        k = scn.n_drifted_features if scn.kind == "virtual" else 1
        perm = rng.permutation(d)
        if scn.action == "corr":       # pick disjoint, strongly correlated pairs
            C = np.abs(np.nan_to_num(np.corrcoef(Xpool, rowvar=False)))
            iu = np.triu_indices(d, 1)
            cand = [(iu[0][o], iu[1][o]) for o in np.argsort(-C[iu])[:8]]
            cand = [cand[i] for i in rng.permutation(len(cand))]
            pairs, used = [], set()
            for a_, b_ in cand:
                if a_ not in used and b_ not in used:
                    pairs.append([int(a_), int(b_)] if rng.random() < .5 else [int(b_), int(a_)])
                    used |= {a_, b_}
        for i, p in enumerate(scn.drift_points):
            if scn.action == "corr":
                fs = pairs[i % len(pairs)]
            else:
                fs = sorted(perm[(i * k) % d: (i * k) % d + k].tolist())
            feat_sets.append(fs)
            gt = fs if scn.kind == "virtual" else []
            events.append(DriftEvent(p, gt, "gradual" if scn.drift_type == "gradual" else "on"))
            if scn.drift_type == "recurrent":
                events.append(DriftEvent(p + scn.recurrent_length, gt, "off"))
        events.sort(key=lambda e: e.t)

    chunks = []
    for t in range(scn.n_chunks):
        X, y = draw(scn.chunk_size)
        for p, fs in zip(scn.drift_points, feat_sets):
            a = _intensity(scn, p, t)
            if a <= 0:
                continue
            rows = rng.random(scn.chunk_size) < a
            if scn.kind == "virtual":
                _apply_virtual(X, rows, fs, scn.action, scn.magnitude, mu, sd, rng)
            else:
                _apply_real(X, y, rows, fs[0], med[fs[0]])
        chunks.append((X, y))

    return Stream(X_ref, y_ref, chunks, events, feats, scn, seed)


# --------------------------------------------------------------------------
# Scenario presets
# --------------------------------------------------------------------------
def preset(name: str) -> List[Scenario]:
    S = []
    if name in ("quick", "full"):
        mags = {"shift": [1.0], "scale": [2.0]} if name == "quick" else \
               {"shift": [0.5, 1.0, 2.0], "scale": [1.5, 2.0, 3.0], "normal": [1.0]}
        ks = [1] if name == "quick" else [1, 2, 3]
        for dt in ["abrupt", "gradual", "recurrent"]:
            for action, mlist in mags.items():
                for m in mlist:
                    for k in ks:
                        S.append(Scenario(f"{dt}-{action}{m:g}-k{k}", dt, "virtual",
                                          action, m, k))
        for dt in ["abrupt", "gradual", "recurrent"]:
            S.append(Scenario(f"{dt}-corr-pair", dt, "virtual", "corr", 1.0, 2))
        for dt in (["abrupt"] if name == "quick" else ["abrupt", "gradual", "recurrent"]):
            S.append(Scenario(f"{dt}-real-relabel", dt, "real", "relabel", 1.0, 1))
        S.append(Scenario("none", "none"))
        return S
    if name == "smoke":
        return [Scenario("abrupt-shift1-k1", "abrupt", "virtual", "shift", 1.0, 1, n_chunks=30,
                         drift_points=(15,)),
                Scenario("none", "none", n_chunks=30)]
    raise ValueError(f"unknown preset {name}")
