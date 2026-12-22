"""Helpers that work with old and new SciPy (Python 3.8 environments ship SciPy <= 1.10,
where ks_2samp has no `axis` argument)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def ks_cols(a, b):
    """Column-wise two-sample KS test. Returns (statistic, pvalue) arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    st = np.empty(a.shape[1])
    p = np.empty(a.shape[1])
    for j in range(a.shape[1]):
        r = stats.ks_2samp(a[:, j], b[:, j])
        st[j], p[j] = r.statistic, r.pvalue
    return st, p
