"""Fig. 1 - ReCAF architecture with drawn icons (Times New Roman, 600 dpi PNG + PDF)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
                     'mathtext.bf': 'Times New Roman:bold'})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)

C = dict(net='#1f6fb2', win='#2b8fd6', lin='#e08a1e', iot='#2e9e6a', det='#7b4fb3', core='#1e3a5f',
         health='#5b6b7a', trust='#c0392b', fuse='#16816d', out1='#c0392b', out2='#1e3a5f', out3='#b07d12')

fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.set_xlim(0, 148); ax.set_ylim(0, 92); ax.set_aspect('equal'); ax.axis('off')


def panel(x, y, w, h, fc, ec, lw=1.0, r=2.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))


def tint(x, y, w, h, c, a=0.14):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2.2', fc=c, ec='none', alpha=a, zorder=2))


def arrow(p0, p1, c='#3a3a3a', lw=1.1, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9, lw=lw, color=c, zorder=z))


def text(x, y, s, fs=8, **kw):
    ax.text(x, y, s, ha='center', va='center', fontsize=fs, zorder=6, linespacing=1.15, **kw)


# ---------------------------------------------------------------- icons (drawn, centred at x, y, size s)
def icon_network(x, y, s, c):
    pts = [(x, y + 0.42 * s), (x - 0.42 * s, y - 0.1 * s), (x + 0.42 * s, y - 0.1 * s), (x - 0.2 * s, y - 0.45 * s),
           (x + 0.2 * s, y - 0.45 * s)]
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 4), (1, 2), (3, 4)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=c, lw=1.1, zorder=5)
    for p in pts:
        ax.add_patch(Circle(p, 0.11 * s, fc='white', ec=c, lw=1.2, zorder=6))


def icon_windows(x, y, s, c):
    g, w = 0.06 * s, 0.4 * s
    for dx, dy in [(-1, 1), (1, 1), (-1, -1), (1, -1)]:
        ax.add_patch(Rectangle((x + (g / 2 if dx > 0 else -w - g / 2), y + (g / 2 if dy > 0 else -w - g / 2)), w, w,
                               fc=c, ec='none', zorder=5))


def icon_terminal(x, y, s, c):
    ax.add_patch(FancyBboxPatch((x - 0.48 * s, y - 0.38 * s), 0.96 * s, 0.76 * s,
                                boxstyle=f'round,pad=0,rounding_size={0.08 * s}', fc=c, ec='none', zorder=5))
    ax.plot([x - 0.3 * s, x - 0.12 * s, x - 0.3 * s], [y + 0.15 * s, y, y - 0.15 * s], color='white', lw=1.4, zorder=6)
    ax.plot([x - 0.05 * s, x + 0.25 * s], [y - 0.17 * s, y - 0.17 * s], color='white', lw=1.4, zorder=6)


def icon_sensor(x, y, s, c):
    ax.add_patch(Circle((x, y - 0.25 * s), 0.12 * s, fc=c, ec='none', zorder=5))
    for r in (0.3, 0.5, 0.7):
        ax.add_patch(Wedge((x, y - 0.25 * s), r * s, 45, 135, width=0.07 * s, fc=c, ec='none', zorder=5))


def icon_brain(x, y, s, c):  # evidential detector: small neural network
    lay = [[-0.25, 0.25], [-0.35, 0, 0.35], [0]]
    xs = [x - 0.4 * s, x, x + 0.4 * s]
    nodes = [[(xs[i], y + v * s) for v in L] for i, L in enumerate(lay)]
    for i in range(2):
        for a in nodes[i]:
            for b in nodes[i + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=0.6, alpha=0.8, zorder=5)
    for L in nodes:
        for p in L:
            ax.add_patch(Circle(p, 0.09 * s, fc='white', ec=c, lw=1.0, zorder=6))


def icon_gauge(x, y, s, c):
    ax.add_patch(Wedge((x, y - 0.2 * s), 0.5 * s, 0, 180, width=0.12 * s, fc='#d9dee3', ec='none', zorder=5))
    ax.add_patch(Wedge((x, y - 0.2 * s), 0.5 * s, 60, 180, width=0.12 * s, fc=c, ec='none', zorder=6))
    a = np.deg2rad(60)
    ax.plot([x, x + 0.38 * s * np.cos(a)], [y - 0.2 * s, y - 0.2 * s + 0.38 * s * np.sin(a)], color='#222', lw=1.2, zorder=7)
    ax.add_patch(Circle((x, y - 0.2 * s), 0.06 * s, fc='#222', zorder=8))


def icon_cusum(x, y, s, c):
    t = np.linspace(0, 1, 40)
    v = np.clip(np.where(t < 0.45, 0.05 * np.sin(18 * t), (t - 0.45) * 1.3), 0, None)
    ax.plot(x - 0.45 * s + 0.9 * s * t, y - 0.35 * s + 0.75 * s * v / v.max(), color=c, lw=1.4, zorder=6)
    ax.plot([x - 0.45 * s, x + 0.45 * s], [y + 0.1 * s] * 2, color='#222', lw=0.8, ls='--', zorder=5)
    ax.plot([x - 0.45 * s, x - 0.45 * s, x + 0.45 * s], [y + 0.45 * s, y - 0.38 * s, y - 0.38 * s], color='#222', lw=0.8, zorder=5)


def icon_funnel(x, y, s, c):
    ax.add_patch(Polygon([(x - 0.5 * s, y + 0.4 * s), (x + 0.5 * s, y + 0.4 * s), (x + 0.1 * s, y - 0.05 * s),
                          (x + 0.1 * s, y - 0.45 * s), (x - 0.1 * s, y - 0.35 * s), (x - 0.1 * s, y - 0.05 * s)],
                         fc=c, ec='none', zorder=6))


def icon_flag(x, y, s, c):
    ax.plot([x - 0.3 * s, x - 0.3 * s], [y - 0.45 * s, y + 0.45 * s], color='#222', lw=1.3, zorder=6)
    ax.add_patch(Polygon([(x - 0.3 * s, y + 0.45 * s), (x + 0.45 * s, y + 0.25 * s), (x - 0.3 * s, y + 0.02 * s)],
                         fc=c, ec='none', zorder=6))


def icon_shield(x, y, s, c):
    ax.add_patch(Polygon([(x, y + 0.5 * s), (x + 0.42 * s, y + 0.32 * s), (x + 0.36 * s, y - 0.12 * s), (x, y - 0.5 * s),
                          (x - 0.36 * s, y - 0.12 * s), (x - 0.42 * s, y + 0.32 * s)], fc=c, ec='none', zorder=6))
    ax.plot([x - 0.17 * s, x - 0.03 * s, x + 0.2 * s], [y, y - 0.15 * s, y + 0.17 * s], color='white', lw=1.6, zorder=7,
            solid_capstyle='round')


def icon_coins(x, y, s, c):
    for k in range(3):
        ax.add_patch(Ellipse((x, y - 0.3 * s + 0.22 * k * s), 0.8 * s, 0.28 * s, fc=c, ec='white', lw=0.8, zorder=6 + k))


# ---------------------------------------------------------------- column titles
for xc, t in [(17.5, 'Telemetry sources'), (51, 'Per-source evidential\ndetection'), (88.5, 'ReCAF fusion layer'),
              (130.5, 'Outputs')]:
    text(xc, 88, t, fs=10, weight='bold', color='#1b1b1b')

# ---------------------------------------------------------------- sources and detectors
src = [('Network flows', 'flow records', C['net'], icon_network),
       ('Windows hosts', 'Win 7 / Win 10 counters', C['win'], icon_windows),
       ('Linux hosts', 'process, memory, disk', C['lin'], icon_terminal),
       ('IoT / IIoT devices', 'seven sensor types', C['iot'], icon_sensor)]
ys = [72, 54, 36, 18]
for (name, sub, col, ic), y in zip(src, ys):
    panel(1, y - 7, 34, 14, '#ffffff', col, lw=1.4)
    tint(1, y - 7, 9.5, 14, col)
    ic(5.8, y, 7.0, col)
    text(22.8, y + 2.4, name, fs=9.2, weight='bold', color='#1b1b1b')
    text(22.8, y - 2.7, sub, fs=7.6, color='#444', style='italic')
    panel(39, y - 7, 24.5, 14, '#f6f1fb', C['det'], lw=1.2)
    icon_brain(44.6, y, 8, C['det'])
    text(56.3, y + 3.0, '60-s window', fs=7.6, color='#333')
    text(56.3, y - 0.2, 'EDL head', fs=8.6, weight='bold', color=C['det'])
    text(56.3, y - 3.6, r'$\mathbf{e}_s(t),\ u_s(t)$', fs=8.4)
    arrow((35.4, y), (38.6, y), c=col, lw=1.3)

# ---------------------------------------------------------------- fusion core
panel(69, 8, 39, 76, '#eef3f8', C['core'], lw=1.6, r=3)
mods = [(70, 'Input health', 'out-of-range and\nfrozen checks ' + r'$H_s(t)$', C['health'], icon_gauge),
        (49, 'Consensus trust', 'leave-one-out agreement,\nCUSUM ' + r'$C_s(t)$', C['trust'], icon_cusum),
        (28, 'Gated fusion', 'class-wise weights\n' + r'$\Sigma_s\, g_s\, \mathbf{W}_s \odot \mathbf{e}_s$', C['fuse'], icon_funnel)]
for y, t, sub, col, ic in mods:
    panel(72, y - 8, 33, 16, '#ffffff', col, lw=1.3)
    ic(78.2, y, 7, col)
    text(94.2, y + 4.2, t, fs=9.2, weight='bold', color=col)
    text(94.2, y - 2.0, sub, fs=7.6, color='#333')
arrow((88.5, 61.6), (88.5, 57.4), c=C['core'], lw=1.3)
arrow((88.5, 40.6), (88.5, 36.4), c=C['core'], lw=1.3)
text(88.5, 13.8, r'gate $g_s(t)\in\{0,1\}$ with hysteresis' + '\nand never-blind rule', fs=7.6, color='#333', style='italic')
for y in ys:
    arrow((63.9, y), (68.6, 46 + (y - 45) * 0.55), c=C['det'], lw=1.0)

# ---------------------------------------------------------------- outputs
outs = [(72, 'Attack decision', r'class $\hat{y}(t)$' + '\n' + r'and uncertainty $u(t)$', C['out2'], icon_shield),
        (46, 'Source-fault flags', 'stuck, noisy or\nreplayed source', C['out1'], icon_flag),
        (20, 'Cost-aware\nacquisition', r'query until $u(t)<\tau$', C['out3'], icon_coins)]
for y, t, sub, col, ic in outs:
    panel(113, y - 8, 34, 16, '#ffffff', col, lw=1.4)
    tint(113, y - 8, 9.5, 16, col, a=0.13)
    ic(117.8, y, 7.5, col)
    text(134.8, y + 3.6, t, fs=9.0, weight='bold', color=col)
    text(134.8, y - 3.4, sub, fs=7.6, color='#333')
arrow((108.4, 32), (112.6, 68), c=C['out2'], lw=1.2)
arrow((108.4, 49), (112.6, 46), c=C['out1'], lw=1.2)
arrow((108.4, 24), (112.6, 20), c=C['out3'], lw=1.2)
text(88.5, 3.0, 'cheapest sources are queried first; expensive network flows only when the fused uncertainty is high',
     fs=7.4, color=C['out3'], style='italic')

fig.tight_layout(pad=0.1)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'Figure_1_ReCAF_architecture.{ext}'), dpi=600)
print('saved')
