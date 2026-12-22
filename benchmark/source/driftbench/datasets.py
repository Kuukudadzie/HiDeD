"""
Datasets for the multi-dataset experiments.

Part A  POOLS   real tabular datasets used as the source of controlled drift
                injection (exact ground truth for WHEN and WHICH features).
Part B  STREAMS benchmark streams with their own drifts at known positions
                (ground truth for WHEN only; no feature-level ground truth).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .inject import DriftEvent, Scenario, Stream

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# name: (file, label column, short description)
POOLS = {
    "wine":          ("wine.csv",          "wine_type", "Wine Quality, d=11"),
    "breast_cancer": ("breast_cancer.csv", "label",     "Breast Cancer Wisconsin, d=30"),
    "elec":          ("elec.csv",          "class",     "Electricity (shuffled), d=6"),
    "weather":       ("weather.csv",       "target",    "NOAA weather, d=8"),
    "covtype":       ("covtype10.csv",     "label",     "Covertype continuous vars, d=10"),
}


def load_pool(name: str) -> tuple[pd.DataFrame, str]:
    f, label, _ = POOLS[name]
    path = os.path.join(DATA, f)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing - run `python fetch_data.py` first")
    df = pd.read_csv(path)
    num = [c for c in df.columns if c != label and pd.api.types.is_numeric_dtype(df[c])]
    df = df[num + [label]].dropna()
    if not set(df[label].unique()) <= {0, 1}:
        df[label] = pd.factorize(df[label])[0]
    # drop constant columns (they break rank/correlation statistics)
    keep = [c for c in num if df[c].nunique() > 1]
    return df[keep + [label]].reset_index(drop=True), label


# --------------------------------------------------------------------------
# Part B: streams with native drift
# --------------------------------------------------------------------------
def _to_stream(X, y, chunk, events_t, name, seed, n_ref_chunks=5, drift_type="abrupt", kind="virtual"):
    n = len(X) // chunk
    X, y = X[: n * chunk], y[: n * chunk]
    ref_n = n_ref_chunks * chunk
    chunks = [(X[i:i + chunk], y[i:i + chunk]) for i in range(ref_n, n * chunk, chunk)]
    ev = [DriftEvent(int(t), [], "on") for t in events_t if 0 <= t < len(chunks)]
    scn = Scenario(name, drift_type, kind, "native", 0, 0, n_chunks=len(chunks),
                   chunk_size=chunk, n_ref_chunks=n_ref_chunks)
    return Stream(X[:ref_n], y[:ref_n], chunks, ev, [f"x{i}" for i in range(X.shape[1])], scn, seed)


def strlearn_stream(seed, n_features=20, drift_type="abrupt", n_chunks=105, chunk_size=200,
                    n_drifts=3, spacing=12):
    """Same generator and drift geometry as the HRDD experiments:
    drift centres at (i + 0.5) * n_chunks / n_drifts. The first 5 chunks
    become the reference, so true drift chunks are shifted by -5."""
    from strlearn.streams import StreamGenerator
    kw = dict(n_chunks=n_chunks, chunk_size=chunk_size, n_features=n_features,
              n_informative=max(1, int(0.3 * n_features)), n_drifts=n_drifts, random_state=seed)
    if drift_type == "gradual":
        kw["concept_sigmoid_spacing"] = spacing
    g = StreamGenerator(**kw)
    Xs, ys = zip(*[g.get_chunk() for _ in range(n_chunks)])
    X, y = np.vstack(Xs), np.concatenate(ys)
    period = n_chunks / n_drifts
    half = 0.0
    if drift_type == "gradual":       # event = start of the 10%-90% transition window
        from scipy.stats import logistic
        half = abs(logistic.ppf(0.10)) / spacing * period / 2
    events = [int(np.floor((i + 0.5) * period - half)) - 5 for i in range(n_drifts)]
    return _to_stream(X, y, chunk_size, events, f"strlearn-{drift_type}-d{n_features}", seed,
                      drift_type=drift_type)


def moa_stream(name, seed, chunk=1000, max_rows=None):
    """SEA / AGRAWAL streams of Gomes et al. (2017): 1M instances, drifts at
    250k, 500k, 750k. These are REAL drifts: the labelling function changes,
    P(X) does not. Unsupervised detectors are expected to fail by design."""
    df = pd.read_csv(os.path.join(DATA, f"{name}.csv"))
    if max_rows:
        df = df.iloc[:max_rows]
    X = df.iloc[:, :-1].to_numpy(float)
    y = pd.factorize(df.iloc[:, -1])[0]
    events = [p // chunk - 5 for p in (250_000, 500_000, 750_000) if p < len(df)]
    return _to_stream(X, y, chunk, events, name, seed,
                      drift_type="gradual" if name.endswith("_g") else "abrupt", kind="real")


def csv_stream(path, label, drift_rows, chunk=500, seed=0):
    """Any CSV in stream order with drift positions given as ROW indices,
    e.g. INSECTS or an IoT capture where the attack start times are known.
    Rows before 5*chunk form the reference."""
    df = pd.read_csv(path)
    num = [c for c in df.columns if c != label and pd.api.types.is_numeric_dtype(df[c])]
    X = df[num].to_numpy(float)
    y = pd.factorize(df[label])[0]
    events = [r // chunk - 5 for r in drift_rows]
    name = os.path.splitext(os.path.basename(path))[0]
    return _to_stream(X, y, chunk, events, name, seed)


STREAMS = {
    "strlearn-abrupt-d10":  lambda s: strlearn_stream(s, 10, "abrupt"),
    "strlearn-gradual-d10": lambda s: strlearn_stream(s, 10, "gradual"),
    "strlearn-abrupt-d30":  lambda s: strlearn_stream(s, 30, "abrupt"),
    "strlearn-gradual-d30": lambda s: strlearn_stream(s, 30, "gradual"),
    "sea_a": lambda s: moa_stream("sea_a", s),
    "sea_g": lambda s: moa_stream("sea_g", s),
    "agr_a": lambda s: moa_stream("agr_a", s),
    "agr_g": lambda s: moa_stream("agr_g", s),
}
DETERMINISTIC = {"sea_a", "sea_g", "agr_a", "agr_g"}     # fixed files: one run only
