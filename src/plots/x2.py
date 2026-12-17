"""X2: is the damage predictable, and does a lifetime budget bound it (x2_pred_vs_meas, x2_lifetime, x2_proxy)."""

import glob
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from plots.style import COL, FULL, TAU_COL, TXT, TXT2, fmt, ms, rows, spearman

def x2(d, md):
    D = []
    for f in sorted(glob.glob(f"{d}/runs/x2_damage/tau*_diag.csv") + glob.glob(f"{d}/runs/x3_width/merge/w1_s*_diag.csv")):
        D += rows(f)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.1), sharex=True, sharey=True)
    md.append("## X2a: predicted vs measured damage per merge round (Permuted-FMNIST-20, full width)\n")
    md.append("| tau | seeds | layer 1 | layer 2 | layer 3 | end-to-end | median meas/pred e2e |")
    md.append("|---|---|---|---|---|---|---|")
    stats = defaultdict(dict)
    for tau in sorted(TAU_COL):
        Dt = [r for r in D if abs(float(r["tau"]) - tau) / tau < 1e-6]
        if not Dt:
            continue
        seeds = sorted({r["seed"] for r in Dt})
        cells, ratio = [], ""
        for i, lay in enumerate(["0", "1", "2", "e2e"]):
            rs = [r for r in Dt if r["layer"] == lay and float(r["pred"]) > 0 and float(r["meas"]) > 0]
            p = np.array([float(r["pred"]) for r in rs])
            q = np.array([float(r["meas"]) for r in rs])
            axs[i].scatter(p, q, s=6, color=TAU_COL[tau], alpha=0.55, lw=0, label=f"τ = {tau:g}")
            rho = spearman(p, q)
            # Spearman within each seed, then mean (pooling seeds mixes their scales)
            per = [spearman([float(r["pred"]) for r in rs if r["seed"] == s],
                            [float(r["meas"]) for r in rs if r["seed"] == s]) for s in seeds]
            stats[tau][lay] = (rho, per)
            cells.append(f"{np.mean(per):.2f} (min {np.min(per):.2f})")
            if lay == "e2e":
                ratio = f"{np.median(q / p):.2f}"
        md.append(f"| {tau:g} | {','.join(seeds)} | " + " | ".join(cells) + f" | {ratio} |")
    for ax, t in zip(axs, ["layer 1", "layer 2", "layer 3", "end to end (sum of layers)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo, hi = 3e-6, 0.5
        ax.plot([lo, hi], [lo, hi], color=TXT2, lw=0.8, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(t, loc="left")
        ax.set_xlabel("predicted")
    axs[0].set_ylabel("measured on unseen inputs")
    fig.suptitle("merge (ours): predicted vs measured damage of each merge round, Permuted-FMNIST-20",
                 x=0.01, ha="left", fontsize=9, y=1.04)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, handletextpad=0.2, markerscale=1.8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{d}/figures/x2_pred_vs_meas.pdf")
    fig.savefig(f"{d}/figures/x2_pred_vs_meas.png", dpi=200)
    md.append("\nCells: Spearman between predicted and measured relative damage over all (round, old task) pairs, "
              "per seed, mean (min). Measured on 2048 test inputs per task the method never sees.\n")

    # ---------------------------------------------------------------- F2c: closed form vs naive predictors
    x2_proxy(d, md, D)

    # ---------------------------------------------------------------- F2b: damage accumulating over a task's life
    # Every task r gets, in each of the 3 layers, an allowance tau * gamma^age in the round at that age (age 0 = the
    # merge right after r is trained). Summed over its whole life and the 3 layers that is at most 3 tau / (1 - gamma),
    # whatever the number of later tasks. Plotted: the predicted damage the task has accumulated (summed over rounds
    # and layers) as a share of that lifetime allowance, against the task's age, so every task shares one ceiling.
    tau, gamma = 1e-3, 0.8
    budget = 3 * tau / (1 - gamma)
    show = [0, 3, 6, 9, 12, 15]
    shade = dict(zip(show, ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"]))   # older = darker
    variants = (("(a) one cap per layer, shared by all old tasks", rows(f"{d}/runs/x2_damage/tau1e-3_s*_diag.csv")),
                (f"(b) one lifetime allowance per task (γ = {gamma})", rows(f"{d}/runs/x2_damage/lifetime_s*_diag.csv")))
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    md.append(f"## X2b: damage accumulated by old tasks (τ = {tau:g}, γ = {gamma}; lifetime allowance 3τ/(1-γ) = "
              f"{budget:.3g}, summed predicted per-layer damage, fixed before training)\n")
    md.append("| variant | seeds | max over tasks of final predicted damage / allowance | tasks over allowance | "
              "acc lost by task 0 (pt) |")
    md.append("|---|---|---|---|---|")
    ages = np.arange(0, 19)
    for i, (ax, (title, R)) in enumerate(zip(axs, variants)):
        R = [r for r in R if r["layer"] == "e2e" and r["cum_pred"] not in ("", None)]
        if not R:
            continue
        seeds = sorted({r["seed"] for r in R})
        cm = defaultdict(list)
        for r in R:
            cm[(int(r["task"]), int(r["round"]))].append(r)
        last = max(k[1] for k in cm)
        if i == 1:                                # the per-task allowance exists only in variant (b)
            ax.axhline(budget, color=TXT, lw=0.9)
            ax.plot(ages, budget * (1 - gamma ** (ages + 1)), color=TXT2, lw=1.0, ls="--", drawstyle="steps-post")
        for u in show:
            xs = sorted(t for (uu, t) in cm if uu == u)
            ys = [np.mean([float(r["cum_pred"]) for r in cm[(u, t)]]) for t in xs]
            ax.plot([t - u for t in xs], ys, color=shade[u], lw=1.8, label=f"task {u}")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("rounds since the task was learned")
        ax.set_xlim(-0.5, last + 0.5)
        ax.set_xticks(range(0, last + 1, 3))
        fin = defaultdict(list)
        for r in R:
            if int(r["round"]) == last:
                fin[r["seed"]].append(float(r["cum_pred"]) / budget)
        mx = np.mean([max(v) for v in fin.values()])
        over = sum(sum(x > 1 for x in v) for v in fin.values())
        acc0 = ms([100 * float(r["cum_acc_drop"]) for r in cm[(0, last)]])
        md.append(f"| {title} | {','.join(seeds)} | {mx:.2f} | {over} (of {sum(len(v) for v in fin.values())}) | "
                  f"{fmt(*acc0, 2)} |")
    axs[0].set_ylim(0, None)
    axs[0].annotate("no per-task limit", (0.03, 0.97), xycoords="axes fraction", fontsize=7,
                    color=TXT, ha="left", va="top")
    axs[1].set_ylim(0, 1.15 * budget)
    axs[1].annotate(f"lifetime allowance 3τ/(1−γ) = {budget:g}", (last, budget), xytext=(0, 3),
                    textcoords="offset points", fontsize=7, color=TXT, ha="right", va="bottom")
    axs[1].annotate("allowance released\nso far (dashed)", (7.0, 0.66 * budget), fontsize=7, color=TXT2,
                    ha="left", va="center")
    axs[0].set_ylabel("predicted damage accumulated\n(relative, summed over layers)")
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, title="old task", title_fontsize=7)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{d}/figures/x2_lifetime.pdf")
    fig.savefig(f"{d}/figures/x2_lifetime.png", dpi=200)
    md.append("")


def x2_proxy(d, md, D):
    """How well does each predictor rank the measured per-layer damage of a merge round (Spearman over all (round,
    old task) pairs, per seed)? Closed form = the method's prediction. Proxy = number of neurons freed in that layer
    and round (what a pruning method knows before pruning)."""
    freed = {}
    for f in glob.glob(f"{d}/runs/x2_damage/tau*_s*.csv") + glob.glob(f"{d}/runs/x3_width/merge/w1_s*.csv"):
        if f.endswith("_diag.csv"):
            continue
        for r in rows(f):
            used = [list(map(int, u.split("/"))) for u in r["used_after_merge"].split(" | ")]
            freed[(float(r["tau"]), r["seed"])] = [[n - u for n, u in zip(FULL, us)] for us in used]
    res = defaultdict(lambda: defaultdict(list))         # predictor -> layer -> [rho per (tau, seed)]
    for tau in sorted(TAU_COL):
        for s in sorted({r["seed"] for r in D}):
            if (tau, s) not in freed:
                continue
            for lay in ("0", "1", "2"):
                rs = [r for r in D if r["layer"] == lay and r["seed"] == s and abs(float(r["tau"]) - tau) / tau < 1e-6
                      and float(r["meas"]) > 0]
                if len(rs) < 5:
                    continue
                meas = [float(r["meas"]) for r in rs]
                res["closed form (ours)"][lay].append(spearman([float(r["pred"]) for r in rs], meas))
                res["neurons freed"][lay].append(spearman([freed[(tau, s)][int(r["round"])][int(lay)] for r in rs],
                                                          meas))
    if not res:
        return
    fig, ax = plt.subplots(figsize=(3.8, 2.3))
    names = ["closed form (ours)", "neurons freed"]
    cols = {"closed form (ours)": COL["M"], "neurons freed": "#9c9c9c"}
    md.append("## X2c: which predictor ranks the measured damage? (Spearman per layer, mean (min) over tau x seed)\n")
    md.append("| predictor | layer 1 | layer 2 | layer 3 | n |")
    md.append("|---|---|---|---|---|")
    for i, nm in enumerate(names):
        m = [np.mean(res[nm][l]) for l in ("0", "1", "2")]
        lo = [np.min(res[nm][l]) for l in ("0", "1", "2")]
        x = np.arange(3) + (i - 0.5) * 0.36
        ax.bar(x, m, width=0.34, color=cols[nm], label=nm, lw=0)
        ax.errorbar(x, m, yerr=[np.array(m) - np.array(lo), np.zeros(3)], fmt="none", ecolor=TXT2, lw=0.8, capsize=2)
        md.append(f"| {nm} | " + " | ".join(f"{a:.2f} ({b:.2f})" for a, b in zip(m, lo)) +
                  f" | {len(res[nm]['0'])} |")
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["layer 1", "layer 2", "layer 3"])
    ax.set_ylim(-0.4, 1.05)
    ax.set_ylabel("Spearman with measured damage")
    ax.set_title("predicting the damage of a merge round", loc="left")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{d}/figures/x2_proxy.pdf")
    fig.savefig(f"{d}/figures/x2_proxy.png", dpi=200)
    md.append("\nBars: mean over (tau, seed); whisker down to the worst one.\n")
