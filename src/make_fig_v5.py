"""Rebuild the paper's measurement-budget figure from per_system.csv."""
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYSTEM_LABELS = {'H4': 'H$_4$', 'H6': 'H$_6$', 'H8': 'H$_8$', 'H10': 'H$_{10}$', 'H2O': 'H$_2$O', 'BeH2': 'BeH$_2$', 'N2': 'N$_2$',
       'H2O-631g-6': 'H$_2$O\n(6)', 'H2O-631g-7': 'H$_2$O\n(7)', 'H2O-631g': 'H$_2$O\n(8)', 'H2O-631g-9': 'H$_2$O\n(9)', 'H2O-631g-10': 'H$_2$O\n(10)'}

def draw_figure(paper_dir):
    systems = pd.read_csv(paper_dir / "per_system.csv")
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    x = np.arange(len(systems))
    ax.axhline(1, color='0.55', lw=0.8, zorder=0)
    ax.errorbar(x - 0.1, systems.bud, yerr=[systems.bud - systems.lo, systems.hi - systems.bud], fmt='o', color='#1f4e9c', ms=6, capsize=3, lw=1.3,
                label='best vs best, per-component budget (95% CI)', zorder=3)
    ax.plot(x - 0.32, systems.tr_practical, '^', color='#5b8fd6', ms=5.5, mfc='none', mew=1.2, label='best vs best, total variance', zorder=2)
    ax.plot(x + 0.2, systems.same_qwc, 's', color='0.35', ms=5, mfc='none', mew=1.2, label='QWC vs QWC, CISD route', zorder=2)
    has_pilot = systems.pilot_same.notna()
    ax.plot(x[has_pilot] + 0.2, systems.pilot_same[has_pilot], 'x', color='#c45a00', ms=6, mew=1.5, label='QWC vs QWC, pilot route (to 16 q)', zorder=2)
    ax.set_yscale('log')
    ax.set_ylim(0.9, 5.2)
    ax.set_yticks([1, 1.5, 2, 3, 4, 5])
    ax.set_yticklabels(['1', '1.5', '2', '3', '4', '5'])
    ax.minorticks_off()
    ax.set_ylabel('Shots saved (×)')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{SYSTEM_LABELS[m]}\n{q} q" for m, q in zip(systems.m, systems.q)])
    ax.set_xlim(-0.6, len(systems) - 0.4)
    handles, labels = ax.get_legend_handles_labels()
    legend_order = [labels.index(t) for t in ('best vs best, per-component budget (95% CI)', 'QWC vs QWC, CISD route', 'best vs best, total variance', 'QWC vs QWC, pilot route (to 16 q)')]
    ax.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order], loc='lower left', frameon=False, ncol=2, bbox_to_anchor=(0, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(paper_dir / 'fig_practical.pdf', bbox_inches='tight')
    plt.close(fig)
    print('figure written')


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parents[1] / "paper"
    paper_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GAUGE_PAPER", default_dir)
    draw_figure(Path(paper_dir))
