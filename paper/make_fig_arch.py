"""Fig. 1 - ReCAF architecture (Times New Roman, 600 dpi PNG + PDF)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold'})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis('off')


def box(x, y, w, h, text, fc='#ffffff', ec='#333333', lw=0.9, fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal',
            linespacing=1.15)


def arrow(x0, y0, x1, y1, style='-|>', ls='-', c='#333333'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=0.8, color=c, ls=ls))


sources = ['Network flows', 'Windows host logs', 'Linux host logs', 'IoT/IIoT telemetry']
ys = [44, 32, 20, 8]
for s, y in zip(sources, ys):
    box(0.4, y - 3.2, 15.4, 6.4, s, fc='#eef2f7')
    box(18.9, y - 3.2, 16.2, 6.4, '60-s window features\n+ temporal context', fc='#ffffff', fs=8.6)
    box(38.2, y - 3.2, 14.2, 6.4, 'Evidential detector\n$\\mathbf{e}_s(t)$, $u_s(t)$', fc='#fdf3e3', fs=8.6)
    arrow(16.1, y, 18.5, y); arrow(35.4, y, 37.8, y)
    # health check taps the raw features
    ax.plot([27, 27], [y - 3.6, y - 5.2], color='#7a7a7a', lw=0.6, ls=':')

box(18.9, 0.4, 33.5, 3.4, 'Input health $H_s(t)$: out-of-range / frozen checks', fc='#f4f4f4', fs=8.4)
box(56, 26, 17, 20, 'Consensus trust\n(leave-one-out\nagreement, one-sided\nCUSUM $C_s(t)$,\nhysteresis gate\n$g_s(t)\\in\\{0,1\\}$)', fc='#e8f3ea', fs=8.6)
box(56, 6, 17, 15, 'Gated evidence\nfusion\n$\\Sigma_s\\, g_s \\mathbf{W}_s \\odot \\mathbf{e}_s$\n(never-blind rule)', fc='#e8f3ea', fs=8.6)
for y in ys:
    arrow(52.4, y, 55.6, 36 if y > 26 else 13.5)
ax.plot([52.4, 54.3, 54.3], [2.1, 2.1, 29], color='#7a7a7a', lw=0.8, ls='--')
arrow(54.3, 29, 55.6, 29, c='#7a7a7a')
arrow(64.5, 25.6, 64.5, 21.4)
box(78, 36, 21, 10, 'Source-fault flags\n(which sensor is stuck,\nnoisy or replayed)', fc='#fbe9e9', fs=8.6)
box(78, 20, 21, 10, 'Attack decision\n$\\hat{y}(t)$ + uncertainty $u(t)$', fc='#fbe9e9', fs=8.6)
box(78, 4, 21, 10, 'Cost-aware sequential\nacquisition (query sources\nuntil $u(t)<\\tau$)', fc='#f4f4f4', fs=8.6)
arrow(73.4, 38, 77.6, 41); arrow(73.4, 13.5, 77.6, 25); arrow(73.4, 10, 77.6, 9)
ax.text(64.5, 50.5, 'ReCAF fusion layer', ha='center', fontsize=10, weight='bold')
ax.text(26.5, 50.5, 'Per-source processing', ha='center', fontsize=10, weight='bold')
ax.text(88.5, 50.5, 'Outputs', ha='center', fontsize=10, weight='bold')
fig.tight_layout(pad=0.2)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'Figure_1_ReCAF_architecture.{ext}'), dpi=600)
print('saved')
