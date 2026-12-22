"""Pairwise empirical-copula comparison of a chunk with the reference (component C).

For every pair (a, b) the bivariate empirical copula of the chunk is compared with that of the reference on a fixed
G x G grid of the unit square (Cramer-von Mises type, as in the two-sample copula test of Remillard and Scaillet 2009):

    T_ab = n m / (n + m) * mean_{g,h} ( C_chunk,ab(u_g, u_h) - C_ref,ab(u_g, u_h) )^2 ,   u_g = g / (G + 1).

Pseudo-observations are within-sample ranks / (size + 1) (average ranks for ties), computed separately in the chunk
and in the reference. T_ab therefore depends on each sample only through its within-sample ranks, so it is unchanged
by any strictly increasing transformation of a feature (marginal drift), like the Spearman, Chatterjee and Hoeffding
components. Unlike those, it compares the whole copula, not one dependence summary: a change of the shape of a
relation that keeps its strength (e.g. a U-shape turning into an inverted U) changes T_ab.

All pairs at once: with B the n x (d G) indicator matrix 1{U_ia <= u_g}, the matrix B'B / n holds C_ab(u_g, u_h) for
every pair, so the cost per chunk is one (d G) x (d G) matrix product.

Standardization (as for the D and xi components): the reference is split many times into a pseudo-chunk of size n and
a pseudo-reference of the remaining rows; z_ab = (T_ab - mean_ab) / sd_ab with the sd floored at a fraction of its
median. The component score is max_ab z_ab; the arg max localizes the pair.
"""
import numpy as np
from scipy.stats import rankdata

GRID = 15
SPLITS = 50
FLOOR = 0.5


def _pseudo(X):
    return rankdata(X, axis=0) / (X.shape[0] + 1.0)


def _copula_tensor(X, grid):
    """C[a, g, b, h] = empirical copula of pair (a, b) at (grid[g], grid[h])."""
    n, d = X.shape
    B = (_pseudo(X)[:, :, None] <= grid[None, None, :]).reshape(n, d * len(grid)).astype(np.float64)
    return (B.T @ B / n).reshape(d, len(grid), d, len(grid))


class CPair:
    def __init__(self, R, seed, n_chunk, grid=GRID, splits=SPLITS, floor=FLOOR):
        d = R.shape[1]
        self.iu = np.triu_indices(d, 1)
        self.pairs = np.column_stack(self.iu)
        self.grid = np.arange(1, grid + 1) / (grid + 1.0)
        self.n = n_chunk
        self.m = len(R)
        self.ref = _copula_tensor(R, self.grid)
        rng = np.random.default_rng(seed)
        sub = []
        for _ in range(splits):
            idx = rng.permutation(len(R))
            sub.append(self._T(_copula_tensor(R[idx[:n_chunk]], self.grid), _copula_tensor(R[idx[n_chunk:]], self.grid),
                               n_chunk, len(R) - n_chunk))
        sub = np.array(sub)
        self.mu = sub.mean(0)
        s = sub.std(0, ddof=1)
        self.s = np.maximum(s, floor * np.median(s))

    def _T(self, C1, C2, n1, n2):
        diff2 = ((C1 - C2) ** 2).mean(axis=(1, 3))          # d x d
        return n1 * n2 / (n1 + n2) * diff2[self.iu]

    def T(self, X):
        return self._T(_copula_tensor(X, self.grid), self.ref, len(X), self.m)

    def z(self, X):
        return (self.T(X) - self.mu) / self.s


def self_test():
    """Invariance to strictly increasing marginal transforms and sensitivity to a strength-preserving shape change."""
    from extension_cases import nonlinear_y
    rng = np.random.default_rng(1)
    n, d = 100, 6
    R = rng.standard_normal((300, d)); R[:, 1] = nonlinear_y(rng, R[:, 0], 'u', 0.95)
    cp = CPair(R, 7, n)
    X = rng.standard_normal((n, d)); X[:, 1] = nonlinear_y(rng, X[:, 0], 'u', 0.95)
    Y = X.copy(); Y[:, 0] = np.exp(Y[:, 0]) + 3; Y[:, 2] = 5 * Y[:, 2] - 1; Y[:, 1] = Y[:, 1] ** 3
    inv = float(np.abs(cp.T(X) - cp.T(Y)).max())
    F = X.copy(); F[:, 1] = -F[:, 1]                        # U -> inverted U
    return dict(invariance_max_abs_diff=inv, z_pair01_same=float(cp.z(X)[0]), z_pair01_flipped=float(cp.z(F)[0]))


CELLS = 4   # fixed in advance: 4 x 4 cells, about 6 chunk points per cell for n = 100


def _onehot(X, k):
    """n x (d k) indicators of the rank-based cell of every feature (within-sample ranks, ties averaged)."""
    n, d = X.shape
    cell = np.minimum((_pseudo(X) * k).astype(int), k - 1)
    B = np.zeros((n, d, k)); B[np.arange(n)[:, None], np.arange(d)[None, :], cell] = 1.0
    return B.reshape(n, d * k)


def _counts(X, k):
    B = _onehot(X, k); d = X.shape[1]
    return (B.T @ B).reshape(d, k, d, k)


class HPair(CPair):
    """Copula-density component H: two-sample chi-square homogeneity statistic on a k x k grid of rank cells.

    For pair (a, b), O1 and O2 are the k x k cell counts of the chunk and the reference (cells from within-sample
    ranks), and T_ab = sum over both samples and all cells of (O - E)^2 / E with pooled expected counts E. Like C it
    depends only on within-sample ranks (invariant to marginal drift); unlike C it compares where the points fall,
    so U-shaped, periodic and mirrored relations that leave the copula's distribution function nearly unchanged
    still move counts between cells. Standardization and the max over pairs as for C.
    """

    def __init__(self, R, seed, n_chunk, cells=CELLS, splits=SPLITS, floor=FLOOR):
        d = R.shape[1]
        self.iu = np.triu_indices(d, 1)
        self.pairs = np.column_stack(self.iu)
        self.k = cells; self.n = n_chunk; self.m = len(R)
        self.ref = _counts(R, cells)
        rng = np.random.default_rng(seed)
        sub = []
        for _ in range(splits):
            idx = rng.permutation(len(R))
            sub.append(self._chi(_counts(R[idx[:n_chunk]], cells), _counts(R[idx[n_chunk:]], cells)))
        sub = np.array(sub)
        self.mu = sub.mean(0)
        s = sub.std(0, ddof=1)
        self.s = np.maximum(s, floor * np.median(s))

    def _chi(self, O1, O2):
        n1 = O1.sum(axis=(1, 3))[0, 0]; n2 = O2.sum(axis=(1, 3))[0, 0]
        P = O1 + O2
        E1 = P * n1 / (n1 + n2); E2 = P * n2 / (n1 + n2)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(P > 0, (O1 - E1) ** 2 / np.where(E1 > 0, E1, 1) + (O2 - E2) ** 2 / np.where(E2 > 0, E2, 1), 0.0)
        return t.sum(axis=(1, 3))[self.iu]

    def T(self, X):
        return self._chi(_counts(X, self.k), self.ref)


if __name__ == '__main__':
    print(self_test())
