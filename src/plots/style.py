"""Shared look of every figure (fixed colour per method, rcParams) and small helpers for reading result CSVs."""

import csv
import glob
import math
import os

import matplotlib

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")      # reproducible PDF metadata: same figure, same bytes
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = {"M": "#257de0", "M-cur": "#257de0", "Eidetic": "#f47230", "CLNP": "#00b894", "GPM": "#f2a600",
       "EWC": "#ee7fac", "prune": "#008a17", "bias fold": "#6a4ce2"}
DASH = {"M-cur": (0, (4, 2))}
LAB = {"M": "merge (ours)", "M-cur": "merge, current task only"}     # display names; other methods keep their key
L = lambda name: LAB.get(name, name)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
TAU_COL = {3e-4: "#84b9f3", 1e-3: "#257de0", 3e-3: "#0e3d7e"}       # sequential blue ramp: small -> large tau
FULL = [1024, 512, 256]

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2.0, "legend.frameon": False, "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def spearman(a, b):
    """Spearman rank correlation (average ranks for ties)."""
    def rank(x):
        x = np.asarray(x, float)
        o = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        for v in np.unique(x):                      # average ties
            m = x == v
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            out += list(csv.DictReader(fh))
    return out


def ms(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (float("nan"), float("nan"), 0)


def fmt(m, s, n, d=3):
    return "--" if n == 0 else (f"{m:.{d}f} ± {s:.{d}f}" if n > 1 else f"{m:.{d}f} (n=1)")
