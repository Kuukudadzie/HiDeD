"""Chatterjee's rank correlation xi_n (Chatterjee 2021, JASA 116, 2009-2022) for all ordered pairs of columns.

General definition (with ties): sort the rows by x, breaking ties in x by the order of the rows (in a chunk the rows
are independent random draws, so this is a random tie-breaking as in Chatterjee's definition, but reproducible);
with r_i = #{j : y_(j) <= y_(i)} and l_i = #{j : y_(j) >= y_(i)},
    xi_n(x -> y) = 1 - n * sum_{i=1}^{n-1} |r_{i+1} - r_i| / (2 * sum_i l_i (n - l_i)).
Without ties this equals 1 - 3 * sum |r_{i+1} - r_i| / (n^2 - 1).
xi tends to 0 under independence and to 1 when y is a measurable function of x.
"""
import numpy as np


def xi_all(X):
    """d x d matrix M with M[a, b] = xi_n(X[:, a] -> X[:, b])."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    S = np.sort(X, axis=0)
    r = np.empty((n, d)); lcount = np.empty((n, d))
    for b in range(d):
        r[:, b] = np.searchsorted(S[:, b], X[:, b], 'right')               # #{j: y_j <= y_i}
        lcount[:, b] = n - np.searchsorted(S[:, b], X[:, b], 'left')       # #{j: y_j >= y_i}
    den = 2.0 * (lcount * (n - lcount)).sum(0)                             # per column b
    M = np.zeros((d, d))
    for a in range(d):
        rs = r[np.argsort(X[:, a], kind='stable')]
        num = n * np.abs(np.diff(rs, axis=0)).sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            M[a] = np.where(den > 0, 1.0 - num / den, 0.0)                 # constant column: no dependence measurable
    return M


def xi_sym(X):
    M = xi_all(X)
    return np.maximum(M, M.T)


def xi_single(x, y):
    """Direct implementation of the definition for one pair (for tests)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    ys = y[np.argsort(x, kind='stable')]
    r = np.array([np.sum(ys <= v) for v in ys], dtype=float)
    l = np.array([np.sum(ys >= v) for v in ys], dtype=float)
    return 1.0 - n * np.abs(np.diff(r)).sum() / (2.0 * (l * (n - l)).sum())


def self_test(seed=2):
    rng = np.random.default_rng(seed)
    out = {}
    Z = rng.standard_normal((50, 4)); Z[:, 1] = np.cos(4 * Z[:, 0]) + 0.1 * Z[:, 1]
    M = xi_all(Z)
    out['max_error_vs_formula'] = max(abs(M[a, b] - xi_single(Z[:, a], Z[:, b])) for a in range(4) for b in range(4) if a != b)
    n = 50; ra = np.argsort(np.argsort(Z[np.argsort(Z[:, 0]), 1])) + 1.0
    out['no_ties_equals_simple_formula'] = abs(M[0, 1] - (1 - 3 * np.abs(np.diff(ra)).sum() / (n * n - 1)))
    T = rng.integers(0, 5, size=(60, 3)).astype(float)
    MT = xi_all(T)
    out['ties_max_error_vs_formula'] = max(abs(MT[a, b] - xi_single(T[:, a], T[:, b])) for a in range(3) for b in range(3) if a != b)
    x = rng.standard_normal(2000)
    out['xi_functional_oscillating'] = xi_all(np.column_stack([x, np.sin(5 * x)]))[0, 1]
    sims = [xi_all(rng.standard_normal((100, 2)))[0, 1] for _ in range(3000)]
    out['null_mean'] = float(np.mean(sims)); out['null_sd'] = float(np.std(sims)); out['theory_sd_sqrt(2/5n)'] = float(np.sqrt(0.4 / 100))
    return out


if __name__ == '__main__':
    print(self_test())
