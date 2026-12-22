"""Fig. 1 of the ICCS paper (five dependence patterns). Generator code extracted from benchmark/make_tables_v5.py and benchmark/extension_cases.py; seed 1, 600 points, c = 0.95. Run from this folder: python plot_types.py"""
from pathlib import Path
import numpy as np
from scipy import special
import matplotlib.pyplot as plt
FIG=Path('.')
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


rng = np.random.default_rng(1)
fig, axes = plt.subplots(1, 5, figsize=(6.2, 1.45))
for ax, (title, kk, flip) in zip(axes, [('X-shape', 'x', False), ('U-shape', 'u', False), ('Inverted U (mirrored)', 'u', True),
                                         ('Periodic, 2', 'cos2', False), ('Periodic, 3', 'cos3', False)]):
    xx = rng.standard_normal(600); yy = nonlinear_y(rng, xx, kk, 0.95)
    if flip:
        yy = -yy
    ax.scatter(xx, yy, s=1.2, color='#333333', alpha=0.6, linewidths=0)
    ax.set_title(title, fontsize=6.5); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    ax.set_aspect('equal')
fig.tight_layout(pad=0.3); fig.savefig(FIG / 'fig_types.pdf', bbox_inches='tight', pad_inches=0.03)
fig.savefig('fig_types.png',dpi=220)
