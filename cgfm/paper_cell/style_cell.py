#
# Shared figure style for the Cell Press submission.
#   - Arial (falls back to Liberation Sans, which has identical metrics, when Arial is not installed;
#     re-render on a machine with Arial, or copy Arial*.ttf to ~/.fonts and delete ~/.cache/matplotlib)
#   - 6-7 pt text at print size, 0.5 pt axes, TrueType fonts embedded in PDF (fonttype 42)
#   - panel labels: bold capital letters (A, B, C ...), 9 pt, top-left
#   - widths: 1 column 85 mm, 1.5 columns 114 mm, 2 columns (full) 174 mm
#   - colours: fixed categorical order (validated colour-blind-safe default palette)
#
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

MM = 1 / 25.4
W1, W15, W2 = 85 * MM, 114 * MM, 174 * MM

_have_arial = any("Arial" == f.name for f in font_manager.fontManager.ttflist)
FONT = "Arial" if _have_arial else "Liberation Sans"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "legend.frameon": False, "legend.handlelength": 1.8,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "lines.linewidth": 1.0, "lines.markersize": 3, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 3, "axes.labelpad": 2, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.dpi": 150, "savefig.dpi": 600, "mathtext.default": "regular",
})

# fixed categorical order; a method keeps its colour in every figure
C = {
    "primary": "#2a78d6",      # CGFM + AR + profile ensemble (or CGFM when no ensemble is shown)
    "phage": "#eb6834",        # CGFM (single model)
    "chronos": "#1baf7a",      # Chronos-2
    "ar": "#eda100",           # AR(8)
    "profile": "#e87ba4",      # 7-day profile
    "ref": "#6250d6",          # CGFM + Chronos-2 ensemble / TimesFM when needed
    "metrics": "#e34948",      # standard CGM metrics
    "other": "#008300",        # CGMformer / other model
    "grey": "#8a8a85", "light": "#d6d6d1", "ink": "#222222",
}
NAME = "CGFM"


def letter(ax, s, x=-0.16, y=1.02, fig=None):
    """Cell-style panel label: bold capital letter at the top-left of the panel."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def htick(ax, ticks=(15, 30, 60, 120, 240, 480, 1440), labels=None):
    """log-scaled forecast-horizon axis (minutes)."""
    from matplotlib.ticker import NullFormatter, NullLocator
    lab = {15: "15 min", 30: "30 min", 60: "1 h", 120: "2 h", 240: "4 h", 480: "8 h", 720: "12 h", 1440: "24 h"}
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(list(ticks)); ax.set_xticklabels(labels or [lab[t] for t in ticks])
    ax.set_xlim(13, 1600)


def save(fig, path, exact=True):
    """Save pdf + png. exact=True keeps the page size of the figure (e.g. 174 mm wide) and reports how far the
    content extends beyond the page on each side (mm); positive numbers mean clipped content -> adjust margins."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())            # inches
    w, h = fig.get_size_inches()
    over = dict(left=-bb.x0, right=bb.x1 - w, bottom=-bb.y0, top=bb.y1 - h)
    msg = ", ".join(f"{k} {v / MM:+.1f}" for k, v in over.items())
    print(f"[{os.path.basename(path)}] page {w / MM:.0f} x {h / MM:.0f} mm; content beyond page (mm): {msg}")
    for ext in ("pdf", "png"):
        if exact:
            fig.savefig(f"{path}.{ext}", dpi=600 if ext == "png" else None)
        else:
            fig.savefig(f"{path}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
