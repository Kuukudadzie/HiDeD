"""Pure-NumPy replacement for the four C routines of scores.c used by core.py.

The C source (scores.c) is not part of the bundle, and a C compiler is usually not available on
Windows. These functions compute the same quantities. core.py uses them automatically when
scores.c is absent. check_pyscores.py compares them with the original Python definitions
(LHRD._test, scipy.stats.ks_2samp, EnergyDetector/MMDDetector, scipy cdist) and with the recorded
scores of the original study.

Signatures follow the ctypes calls in core.py: results are written into the last argument.
"""
import numpy as np


def _auc_sorted(sorted_ref, cur):
    # identical to driftbench.detectors.lhrd._auc_sorted
    N, V = sorted_ref.shape
    out = np.empty(V)
    for j in range(V):
        c = sorted_ref[:, j]
        lo = np.searchsorted(c, cur[:, j], "left")
        hi = np.searchsorted(c, cur[:, j], "right")
        out[j] = (lo + 0.5 * (hi - lo)).sum()
    return out / (len(cur) * N)


def ranks(sv, sd, vm, V, N, n, v, loc, disp):
    """Mann-Whitney location effect |2A-1| and dispersion effect on absolute deviations from the
    reference view medians, for every view (as in LHRD._scores, but returned separately)."""
    loc[:] = np.abs(2 * _auc_sorted(np.asarray(sv), V) - 1)
    disp[:] = np.abs(2 * _auc_sorted(np.asarray(sd), np.abs(V - vm)) - 1)


def ksmax(sortedR, Z, N, n, d, out):
    """Largest two-sample KS statistic over the columns (same value as scipy.stats.ks_2samp)."""
    best = 0.0
    for j in range(d):
        a = np.asarray(sortedR[:, j])
        b = np.sort(Z[:, j])
        allv = np.concatenate([a, b])
        cdf_a = np.searchsorted(a, allv, "right") / N
        cdf_b = np.searchsorted(b, allv, "right") / n
        best = max(best, float(np.max(np.abs(cdf_a - cdf_b))))
    out[0] = best


def pairterms(a, b, p, na, nb, d, P, same, out):
    """For each index pair (i, j) in p: mean Euclidean distance between the rows of a[:, [i, j]]
    and b[:, [i, j]] over all row pairs (self-distances included when a is b)."""
    for k in range(P):
        i, j = int(p[k, 0]), int(p[k, 1])
        di = a[:, i][:, None] - b[:, i][None, :]
        dj = a[:, j][:, None] - b[:, j][None, :]
        out[k] = np.sqrt(di * di + dj * dj).mean()


def globalterms(a, b, na, nb, d, same, gamma, out):
    """out[0]: mean Euclidean distance; out[1]: mean Gaussian kernel exp(-gamma * squared distance),
    over all row pairs (self-pairs included when a is b)."""
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    sq = np.maximum(sq, 0.0)
    if same:
        np.fill_diagonal(sq, 0.0)
    out[0] = np.sqrt(sq).mean()
    out[1] = np.exp(-gamma * sq).mean()
