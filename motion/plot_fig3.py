"""Fig. 3 of the ICCS paper: within-window ranks of the U pair (channels 43, 15) for participants 5-8,
stepper (top) and cross trainer (bottom). Drawn at its printed size (0.9 of the LNCS text width).

Run from this folder:  python plot_fig3.py      -> DSAD_U_X.pdf
(plot.py draws the earlier three-row version that also shows the walking record.)
"""
from screen import *
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2,
                     'ytick.major.size': 2})
U1 = np.load(p / 'U1.npy')
fig, axs = plt.subplots(2, 4, figsize=(4.32, 2.45), sharex=True, sharey=True)
for j in range(4):
    for m in (0, 1):
        ax = axs[m, j]
        x = U1[j + 4, m, 3:]                      # participant j+5; windows 4-60
        z = ranks(x) / 126
        ax.hexbin(*z.reshape(-1, 2).T, gridsize=30, cmap='Blues' if not m else 'Oranges',
                  mincnt=1, bins='log', linewidths=.1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.set_xticklabels(['0', '.5', '1']); ax.set_yticklabels(['0', '.5', '1'])
        ax.set_title('$Q_U$ = %.2f' % diag(x)[:, 0, 1, 1].mean(), pad=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_aspect('equal')
    axs[0, j].annotate('Participant %d' % (j + 5), xy=(0.5, 1.22), xycoords='axes fraction', ha='center',
                       weight='bold', fontsize=7)
axs[0, 0].set_ylabel('Stepper\narm gyro Z, rank'); axs[1, 0].set_ylabel('Cross trainer\narm gyro Z, rank')
fig.supxlabel('Left-leg magnetometer X, rank', fontsize=7, y=0.02)
fig.subplots_adjust(left=0.13, right=0.99, bottom=0.14, top=0.87, wspace=0.16, hspace=0.36)
fig.savefig(p / 'DSAD_U_X.pdf')
fig.savefig(p / 'DSAD_U_X.png', dpi=300)
plt.close(fig)
