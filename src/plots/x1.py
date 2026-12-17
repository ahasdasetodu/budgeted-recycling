"""X1: re-route vs delete after one task pair (x1_frontier)."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from plots.style import COL, GRID, TXT2, L, fmt, ms, rows

X1_BASE = {"M": "multi", "bias fold": "bias", "prune": "prune", "Eidetic": "eidetic"}
NOISE = 0.1          # points: below this, accuracy differences on the 5000 task-A test images are noise


def x1_load(d):
    R = rows(f"{d}/runs/x1_pair/s*.csv")
    fine = rows(f"{d}/runs/x1_pair/clnp_fine.csv")
    if fine:          # finer CLNP pruning grid: replaces the coarse CLNP rows of the same seeds
        fs = {r["seed"] for r in fine}
        R = [r for r in R if not (r["method"].startswith("clnp") and r["seed"] in fs)] + fine
    return R


def x1_ref(R):
    """Per seed: accuracy of the normally trained network (no L1), the common reference for every method's drop."""
    return {r["seed"]: float(r["acc_before"]) for r in R if r["method"] == "multi"}


def x1_drop(r, ref):
    return ref[r["seed"]] - float(r["acc_A"])


def x1_curve(R, method, seeds):
    """Mean over seeds per knob value, in knob order: [(knob, freed %, drop pt, logit change, n)].
    The drop is measured from the normally trained network, so CLNP's L1 training cost counts too."""
    ref = x1_ref(R)
    by = defaultdict(list)
    for r in R:
        if r["method"] == method and r["seed"] in seeds:
            by[float(r["param"])].append(r)
    out = []
    for k in sorted(by):
        rs = by[k]
        out.append((k, 100 * np.mean([float(r["frac_freed"]) for r in rs]),
                    100 * np.mean([x1_drop(r, ref) for r in rs]),
                    np.mean([float(r["logit_rel"]) for r in rs]), len(rs)))
    return out


def best_at_1pt(R, method, seed, own=False):
    """Most freed with <= 1 pt lost, vs the common reference (default) or vs the method's own starting network."""
    ref = x1_ref(R)
    c = [(float(r["frac_freed"]), float(r["logit_rel"])) for r in R if r["method"] == method and r["seed"] == seed
         and ((float(r["acc_before"]) - float(r["acc_A"])) if own else x1_drop(r, ref)) <= 0.01]
    return max(c) if c else (0.0, float("nan"))


def x1(d, md):
    R = x1_load(d)
    seeds = sorted({r["seed"] for r in R if r["method"] == "multi"})
    seeds = [s_ for s_ in seeds if all(any(r["seed"] == s_ and r["method"].startswith(p) for r in R)
                                      for p in ("clnpw", "eidetic", "prune"))]       # only complete seeds
    # CLNP: the L1 strength (on weights, as in the paper) with the most freed at <= 1 pt, mean over seeds
    lams = sorted({r["method"] for r in R if r["method"].startswith("clnpw@")})
    clnp = max(lams, key=lambda m: np.mean([best_at_1pt(R, m, s)[0] for s in seeds])) if lams else None
    methods = dict(X1_BASE, CLNP=clnp)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    md.append("## X1: re-route vs delete (one task pair, FMNIST classes 0-4, seeds " + ",".join(seeds) + ")\n")
    md.append(f"CLNP: L1 on weights, strength {clnp.split('@')[1] if clnp else '--'} (best of {len(lams)} by "
              "mean % freed at <= 1 pt).\n")
    md.append("| method | % freed at <= 1 pt lost vs normally trained net | ... vs its own starting net | logit change |")
    md.append("|---|---|---|---|")
    for name in ["M", "CLNP", "bias fold", "prune", "Eidetic"]:
        m = methods[name]
        if m is None:
            continue
        cur = x1_curve(R, m, seeds)
        if name == "Eidetic":       # margins that stop at the same step give identical points
            cur = [c for i, c in enumerate(cur) if i == 0 or c[1:4] != cur[i - 1][1:4]]
        ls = (0, (4, 2)) if name == "Eidetic" else "-"
        fr = [c[1] for c in cur]
        axs[0].plot(fr, [c[2] for c in cur], color=COL[name], ls=ls, marker="o", ms=3.5, label=L(name))
        axs[1].plot(fr, [max(c[3], 1e-7) for c in cur], color=COL[name], ls=ls, marker="o", ms=3.5)
        b = [best_at_1pt(R, m, s) for s in seeds]
        a = ms([100 * x[0] for x in b])
        cands = lams if name == "CLNP" else [m]       # each view picks CLNP's best L1 strength for itself
        a_own = max((ms([100 * best_at_1pt(R, c_, s_, own=True)[0] for s_ in seeds]) for c_ in cands),
                    key=lambda t: t[0])
        md.append(f"| {L(name)}{' (retrains on task data)' if name == 'Eidetic' else ''} | {fmt(*a, 1)} | "
                  f"{fmt(*a_own, 1)} | {np.nanmean([x[1] for x in b]):.2g} |")
    ax = axs[0]
    ax.axhspan(-NOISE, NOISE, color=GRID, alpha=0.7, lw=0)
    ax.annotate("test noise", (2, 0), fontsize=7, color=TXT2, va="center")
    ax.axhline(1.0, color=TXT2, lw=0.8, ls=":")
    ax.annotate("1 point", (78, 1.0), xytext=(0, -2), textcoords="offset points", fontsize=7, color=TXT2, va="top")
    ax.set_yscale("symlog", linthresh=1, linscale=1.2)
    ax.set_ylim(-2, 80)
    ax.set_yticks([-1, 0, 1, 10])
    ax.set_yticklabels(["−1", "0", "1", "10"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("hidden neurons freed (%)")
    ax.set_ylabel("task-A accuracy lost vs the\nnormally trained net (points)")
    ax.set_title("(a) accuracy cost of freeing", loc="left")
    ax.legend(loc="upper left", handlelength=2.2)
    ax = axs[1]
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 50)
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1, 10])
    ax.set_yticklabels(["≤10⁻⁷", "10⁻⁵", "10⁻³", "10⁻¹", "10"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("hidden neurons freed (%)")
    ax.set_ylabel("relative change of old-task logits")
    ax.set_title("(b) how much the function changes", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(f"{d}/figures/x1_frontier.pdf")
    fig.savefig(f"{d}/figures/x1_frontier.png", dpi=200)
    md.append("\nEach curve is one knob swept (tau for the rungs, the pruning fraction for CLNP, the margin for Eidetic), "
              "mean over seeds. Eidetic is dashed: it retrains the task after every pruning step.\n")
