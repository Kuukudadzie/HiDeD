"""
Evaluation metrics (all at chunk resolution).

Detection
  * TP / missed: an event is detected if an alarm falls in its tolerance
    window [t_event, min(t_event + tol, t_next_event)). Only the first alarm
    in the window counts as the TP.
  * false alarms: every other alarm (outside windows, or repeated in a window).
  * precision, recall, F1, mean detection delay (chunks, TPs only).
  * D1, D2, R: the alarm-localization / coverage / count measures used in
    the HRDD experiments (github.com/ZSKPP/HRDD):
      D1 = mean distance from each alarm to its nearest true drift
      D2 = mean distance from each true drift to its nearest alarm
      R  = |n_true / n_alarms - 1|
Localization (only for detectors that output per-feature scores, only on
detected virtual-drift events, scores taken at the detecting chunk)
  * top1: highest-scored feature is one of the drifted ones
  * prec@k: |top-k ∩ drifted| / k, with k = number of drifted features
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def evaluate(events, detections: List[int], scores: Dict[int, Optional[np.ndarray]],
             n_chunks: int, tol: int = 10) -> dict:
    n_det = len(detections)
    out = dict(n_alarms=n_det)
    true_t = [e.t for e in events]

    # --- no-drift control --------------------------------------------------
    if not events:
        out.update(false_alarms=n_det, far_per_chunk=n_det / n_chunks)
        return out

    # --- matching --------------------------------------------------------------
    used, delays, tp = set(), [], 0
    top1, preck = [], []
    for i, e in enumerate(events):
        end = min(e.t + tol, events[i + 1].t if i + 1 < len(events) else n_chunks)
        hits = [d for d in detections if e.t <= d < end and d not in used]
        if hits:
            d = hits[0]
            used.add(d)
            tp += 1
            delays.append(d - e.t)
            s = scores.get(d)
            if e.features and s is not None:
                k = len(e.features)
                order = np.argsort(-s)
                top1.append(float(order[0] in e.features))
                preck.append(len(set(order[:k]) & set(e.features)) / k)
    fa = n_det - tp
    prec = tp / n_det if n_det else 0.0
    rec = tp / len(events)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    out.update(
        tp=tp, missed=len(events) - tp, false_alarms=fa,
        precision=prec, recall=rec, f1=f1,
        delay=float(np.mean(delays)) if delays else np.nan,
        D1=float(np.mean([min(abs(d - a) for a in true_t) for d in detections])) if n_det else np.nan,
        D2=float(np.mean([min(abs(a - d) for d in detections) for a in true_t])) if n_det else np.nan,
        R=abs(len(true_t) / n_det - 1.0) if n_det else np.nan,
        loc_top1=float(np.mean(top1)) if top1 else np.nan,
        loc_preck=float(np.mean(preck)) if preck else np.nan,
    )
    return out
