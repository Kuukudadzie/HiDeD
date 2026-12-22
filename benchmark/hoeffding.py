"""Hoeffding's D (Hoeffding 1948, Ann. Math. Statist. 19, 546-557) for all pairs of columns at once.

Scaling as in Hmisc::hoeffd: 30 x Hoeffding's original D, range -0.5 to 1 without ties, 1 for a
strictly monotone relation, expectation 0 under independence (D is an unbiased U-statistic).

With R_i, S_i the mid-ranks of x_i, y_i and the bivariate rank
  Q_i = 1 + sum_{j != i} phi(x_j, x_i) phi(y_j, y_i),   phi(u, v) = 1 if u < v, 1/2 if u = v, 0 otherwise
(the tie convention of SAS PROC CORR: a point tied on one coordinate and smaller on the other counts 1/2,
a point tied on both counts 1/4):
  D1 = sum (Q_i - 1)(Q_i - 2)
  D2 = sum (R_i - 1)(R_i - 2)(S_i - 1)(S_i - 2)
  D3 = sum (R_i - 2)(S_i - 2)(Q_i - 1)
  D  = 30 [(n-2)(n-3) D1 + D2 - 2(n-2) D3] / [n(n-1)(n-2)(n-3)(n-4)]
Without ties this is Hoeffding's statistic; with ties the result does not depend on the order of the rows.
"""
import numpy as np
from scipy.stats import rankdata


def hoeffding_all(X):
    """d x d matrix of Hoeffding's D for every pair of columns of X (n x d, n >= 5)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    R = rankdata(X, axis=0)                                              # mid-ranks
    L = (X[None, :, :] < X[:, None, :]) + 0.5 * (X[None, :, :] == X[:, None, :])   # L[i, j, k] = phi(x_jk, x_ik)
    L[np.arange(n), np.arange(n), :] = 0.0                               # j != i
    A = L.transpose(0, 2, 1)                                             # (i, k, j)
    Q = 1.0 + A @ A.transpose(0, 2, 1)                                   # (i, a, b): bivariate rank
    D1 = ((Q - 1) * (Q - 2)).sum(0)
    P = (R - 1) * (R - 2)
    D2 = P.T @ P
    T = R - 2
    D3 = np.einsum('ia,ib,iab->ab', T, T, Q - 1)
    return 30.0 * ((n - 2) * (n - 3) * D1 + D2 - 2 * (n - 2) * D3) / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))


def _phi(z):
    # Hoeffding's kernel on 5 points (x, y): product of sign-difference terms
    x, y = z[:, 0], z[:, 1]
    a = (float(x[0] >= x[1]) - float(x[0] >= x[2])) * (float(x[0] >= x[3]) - float(x[0] >= x[4]))
    b = (float(y[0] >= y[1]) - float(y[0] >= y[2])) * (float(y[0] >= y[3]) - float(y[0] >= y[4]))
    return 0.25 * a * b


def hoeffding_bruteforce(x, y):
    """Definition as a U-statistic over ordered 5-tuples (for tests only; O(n^5))."""
    from itertools import permutations
    z = np.column_stack([x, y])
    vals = [_phi(z[list(p)]) for p in permutations(range(len(x)), 5)]
    return 30.0 * np.mean(vals)


def hoeffding_ties_direct(x, y):
    """Direct loop implementation of the tie convention above (for tests only)."""
    n = len(x)
    R, S = rankdata(x), rankdata(y)
    phi = lambda u, v: 1.0 if u < v else (0.5 if u == v else 0.0)  # noqa: E731
    Q = np.array([1 + sum(phi(x[j], x[i]) * phi(y[j], y[i]) for j in range(n) if j != i) for i in range(n)])
    D1 = ((Q - 1) * (Q - 2)).sum(); D2 = ((R - 1) * (R - 2) * (S - 1) * (S - 2)).sum(); D3 = ((R - 2) * (S - 2) * (Q - 1)).sum()
    return 30.0 * ((n - 2) * (n - 3) * D1 + D2 - 2 * (n - 2) * D3) / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))


def self_test(seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    # 1. agreement with the U-statistic definition
    errs = []
    for _ in range(5):
        Z = rng.standard_normal((9, 3)); Z[:, 1] += Z[:, 0] ** 2
        H = hoeffding_all(Z)
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            errs.append(abs(H[a, b] - hoeffding_bruteforce(Z[:, a], Z[:, b])))
    out['max_error_vs_definition'] = max(errs)
    # 1b. ties: agreement with the direct implementation, and independence of the row order
    Z = rng.integers(0, 4, size=(40, 3)).astype(float)
    H = hoeffding_all(Z); P = rng.permutation(40)
    out['ties_max_error_vs_direct'] = max(abs(H[a, b] - hoeffding_ties_direct(Z[:, a], Z[:, b])) for a, b in [(0, 1), (0, 2), (1, 2)])
    out['ties_row_order_effect'] = float(np.abs(H - hoeffding_all(Z[P])).max())
    # 2. monotone relation gives 1; symmetry
    x = rng.standard_normal(60)
    H = hoeffding_all(np.column_stack([x, np.exp(x)]))
    out['monotone_D'] = H[0, 1]
    out['symmetric'] = bool(np.allclose(H, H.T))
    # 3. mean 0 under independence
    sims = [hoeffding_all(rng.standard_normal((100, 2)))[0, 1] for _ in range(2000)]
    out['null_mean'] = float(np.mean(sims)); out['null_mean_se'] = float(np.std(sims) / np.sqrt(len(sims)))
    return out


if __name__ == '__main__':
    print(self_test())
