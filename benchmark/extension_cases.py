"""New dependence alternatives for the pair experiment (extension requested by P. Porwik, Nov 2026).

Every alternative keeps BOTH marginals exactly standard normal, so that only the dependence
changes. A nonlinear relation y = h(x) is defined through its copula. If u = Phi(x) is uniform
and G(u) is also uniform, then y0 = Phi^-1(G(u)) is standard normal, and the strength c mixes it
with independent noise: y = c*y0 + sqrt(1 - c^2)*e is again exactly standard normal.

  x     X-shape, the original study's sign mixture: y0 = S*x with an independent random sign S.
  u     U-shape: G(u) = |2u - 1|. y0 is an increasing function of |x|, hence of x^2, so (x, y0)
        has the same copula as (x, x^2).
  cos2, cos3  periodic: G(u) = |2*frac(k*u) - 1| with k = 2, 3. y0 is an increasing function of
        cos(2*pi*k*u), i.e. a cosine link with k periods on the probability scale. (k = 1 is the
        U-shape.)
  sin1  periodic contrast: G(u) = 1/2 + arcsin(sin(2*pi*u))/pi. y0 is an increasing function of
        sin(2*pi*u). Unlike the cosine links, it has a clear Pearson and Spearman correlation.

Population check (check_population() below, 2e6 draws, c = 0.95): Pearson and Spearman
correlations are 0.00 for x, u, cos2 and cos3, and -0.54 / -0.71 for sin1.

Shape changes of the linearly correlated pair (3, 4) (Gaussian, rho = 0.6, always monitored):
  shape-mixture  each row is Gaussian with rho = 0.95 or 0.25 with probability 1/2. The Pearson
                 correlation stays exactly 0.6; Spearman moves from 0.575 to 0.590.
  shape-clayton  Clayton copula with the same Kendall tau as the Gaussian (tau = 0.410,
                 theta = 1.388); Pearson 0.589, Spearman 0.575.
"""
import numpy as np
from scipy import special, stats

KIND_ZERO_CORR = ['x', 'u', 'cos2', 'cos3']


def _ndtri(G):
    return special.ndtri(np.clip(G, 1e-15, 1 - 1e-15))


def nonlinear_y(rng, x, kind, c):
    """Second coordinate with an exactly N(0,1) marginal and the given dependence on x."""
    n = len(x)
    if kind == 'x':
        y0 = rng.choice([-1., 1.], n) * x
    else:
        u = special.ndtr(x)
        if kind == 'u':
            G = np.abs(2 * u - 1)
        elif kind in ('cos2', 'cos3'):
            k = int(kind[-1])
            G = np.abs(2 * np.mod(k * u, 1.0) - 1)
        elif kind == 'sin1':
            G = 0.5 + np.arcsin(np.sin(2 * np.pi * u)) / np.pi
        else:
            raise ValueError(kind)
        y0 = _ndtri(G)
    return c * y0 + np.sqrt(1 - c * c) * rng.standard_normal(n)


def gaussian_pair(rng, n, rho):
    x = rng.standard_normal(n)
    return x, rho * x + np.sqrt(1 - rho * rho) * rng.standard_normal(n)


def shape_pair(rng, n, kind):
    """Replacement for the Gaussian rho = 0.6 pair (3, 4), with N(0,1) marginals."""
    if kind == 'mixture':
        m = rng.random(n) < 0.5
        xa, ya = gaussian_pair(rng, n, 0.95)
        xb, yb = gaussian_pair(rng, n, 0.25)
        return np.where(m, xa, xb), np.where(m, ya, yb)
    if kind == 'clayton':
        tau = 2 / np.pi * np.arcsin(0.6)
        theta = 2 * tau / (1 - tau)
        V = rng.gamma(1 / theta, 1.0, n)
        U1 = (1 + rng.exponential(size=n) / V) ** (-1 / theta)
        U2 = (1 + rng.exponential(size=n) / V) ** (-1 / theta)
        return _ndtri(U1), _ndtri(U2)
    raise ValueError(kind)


def check_population(n=2_000_000, seed=20261122):
    """Pearson/Spearman correlation and marginal check of every construction (Monte Carlo)."""
    rng = np.random.default_rng(seed)
    rows = []
    x = rng.standard_normal(n)
    sub = rng.choice(n, 200_000, replace=False)
    for kind in ['x', 'u', 'cos2', 'cos3', 'sin1']:
        for c in [0.95, 0.8, 0.6]:
            y = nonlinear_y(rng, x, kind, c)
            rows.append(dict(relation=kind, strength=c, pearson=np.corrcoef(x, y)[0, 1],
                             spearman=stats.spearmanr(x[sub], y[sub])[0], sd_y=y.std(),
                             ks_y_vs_normal=stats.kstest(y[sub], 'norm').statistic))
    for kind in ['gaussian', 'mixture', 'clayton']:
        a, b = gaussian_pair(rng, n, 0.6) if kind == 'gaussian' else shape_pair(rng, n, kind)
        rows.append(dict(relation='pair(3,4) ' + kind, strength=np.nan, pearson=np.corrcoef(a, b)[0, 1],
                         spearman=stats.spearmanr(a[sub], b[sub])[0], sd_y=b.std(),
                         ks_y_vs_normal=stats.kstest(b[sub], 'norm').statistic))
    return rows


if __name__ == '__main__':
    import pandas as pd
    print(pd.DataFrame(check_population()).round(3).to_string(index=False))
