"""X3: capacity over a long sequence: width sweep, recycling of old tasks' neurons, ACC vs BWT trade-off."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from plots.style import COL, DASH, FULL, TXT, TXT2, L, fmt, ms, rows

WIDTHS = [0.125, 0.25, 0.5, 1]
WLAB = {0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 1: "1"}


def x3_runs(d):
    """{method: {width: [row per seed]}}; EWC: lambda picked per width by seed-0 ACC."""
    out = defaultdict(lambda: defaultdict(list))
    for name, pat in (("M", "merge/w{}_s*.csv"), ("M-cur", "merge_cur/w{}_s*.csv"), ("Eidetic", "eidetic/w{}_s*.csv"),
                      ("CLNP", "clnp/w{}_s*.csv"), ("GPM", "gpm/w{}_*.csv"), ("EWC", "ewc/w{}_s*.csv")):
        for w in WIDTHS:
            R = [r for r in rows(f"{d}/runs/x3_width/" + pat.format(w)) if "_diag" not in r.get("config", "")]
            R = [r for r in R if r.get("layer") is None]
            if name == "EWC" and R:
                s0 = [r for r in R if r["seed"] == "0"]
                lam = max(s0, key=lambda r: float(r["ACC"]))["energy"] if s0 else None
                R = [r for r in R if r["energy"] == lam]
                for r in R:
                    r["_lam"] = lam
            out[name][w] = R
    return out


def x3(d, md):
    X = x3_runs(d)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    md.append("## X3a: Permuted-FMNIST-20, ACC / BWT / LA vs trunk width (mean ± std over seeds)\n")
    md.append("| method | width | n | ACC | BWT | LA |")
    md.append("|---|---|---|---|---|---|")
    order = ["M", "M-cur", "Eidetic", "GPM", "EWC", "CLNP"]
    ends = []
    for name in order:
        xs, m_, s_ = [], [], []
        for w in WIDTHS:
            R = X[name][w]
            if not R:
                continue
            a = ms([float(r["ACC"]) for r in R])
            b = ms([float(r["BWT"]) for r in R])
            la = ms([float(r["LA"]) for r in R])
            extra = f" (λ = {R[0]['_lam']})" if name == "EWC" else ""
            md.append(f"| {name}{extra} | {WLAB[w]} | {a[2]} | {fmt(*a)} | {fmt(*b)} | {fmt(*la)} |")
            xs.append(w)
            m_.append(a[0])
            s_.append(a[1])
        if not xs:
            continue
        xs, m_, s_ = map(np.array, (xs, m_, s_))
        ax.fill_between(xs, m_ - s_, m_ + s_, color=COL[name], alpha=0.15 if name != "M-cur" else 0.08, lw=0)
        ax.plot(xs, m_, color=COL[name], ls=DASH.get(name, "-"), marker="o", ms=4, label=L(name))
        ends.append((m_[-1], name, xs[-1]))
    # direct labels at the right end, nudged apart
    ends.sort()
    last = -1
    for y, name, x in ends:
        y_ = max(y, last + 0.012)
        ax.annotate(L(name), (x, y), xytext=(x * 1.08, y_), textcoords="data", fontsize=7.5, color=TXT, va="center")
        last = y_
    ax.set_xscale("log", base=2)
    ax.set_xticks(WIDTHS)
    ax.set_xticklabels([f"{WLAB[w]}\n{int(FULL[0] * w)}-{int(FULL[1] * w)}-{int(FULL[2] * w)}" for w in WIDTHS])
    ax.set_xlim(0.11, 2.2)
    ax.set_xlabel("trunk width (hidden sizes)")
    ax.set_ylabel("ACC after 20 tasks")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(f"{d}/figures/x3_width.pdf")
    fig.savefig(f"{d}/figures/x3_width.png", dpi=200)

    # gap table M - M-cur
    md.append("\n**M - M-cur (ACC, per seed paired):**\n")
    md.append("| width | gap mean ± std | n |")
    md.append("|---|---|---|")
    for w in WIDTHS:
        a = {r["seed"]: float(r["ACC"]) for r in X["M"][w]}
        b = {r["seed"]: float(r["ACC"]) for r in X["M-cur"][w]}
        g = [a[s] - b[s] for s in a if s in b]
        md.append(f"| {WLAB[w]} | {fmt(*ms(g))} | {len(g)} |")
    md.append("")

    # ---------------------------------------------------------------- F3b: recycling at width 1/4
    w = 0.25
    sizes = [int(n * w) for n in FULL]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    R = X["M"][w]
    md.append(f"## X3b: recycling at width {WLAB[w]} ({'-'.join(map(str, sizes))})\n")
    if R:
        T = len(R[0]["used_after_merge"].split(" | "))
        cur, old = np.zeros((len(R), T)), np.zeros((len(R), T))
        for i, r in enumerate(R):
            used = [list(map(int, u.split("/"))) for u in r["used_after_merge"].split(" | ")]
            fo = [list(map(int, b.split(":")[0].split("/"))) for b in r["freed_old:newer_mass"].split(" | ")]
            for t in range(T):
                freed = sum(sizes) - sum(used[t])
                old[i, t] = sum(fo[t])
                cur[i, t] = freed - old[i, t]
        ax = axs[0]
        t_ = np.arange(T)
        N = sum(sizes)
        ax.bar(t_, 100 * cur.mean(0) / N, width=0.8, color="#84b9f3", label="from the task just trained", lw=0)
        ax.bar(t_, 100 * old.mean(0) / N, width=0.8, bottom=100 * cur.mean(0) / N, color=COL["M"],
               label="from older tasks", lw=0)
        ax.set_ylim(0, 1.12 * 100 * (cur + old).mean(0).max() / N)
        ax.set_xlabel("merge round (after task)")
        ax.set_ylabel(f"freed this round\n(% of all {N} hidden neurons)")
        ax.set_title("(a) merge (ours): what each round frees", loc="left")
        ax.legend(loc="upper right")
        ax.set_xticks(range(0, T, 3))
        share = old[:, 5:].sum() / max((old + cur)[:, 5:].sum(), 1)
        md.append(f"M, rounds >= 5: {100 * share:.0f} % of the freed neurons belong to older tasks "
                  f"(mean over {len(R)} seeds).\n")
    ax = axs[1]
    N = sum(sizes)
    md.append(f"| method | free neurons when task 5 / 10 / 19 starts (all layers, of {N}) | layer 3 (of {sizes[2]}) |")
    md.append("|---|---|---|")
    for name in ["Eidetic", "M", "M-cur", "CLNP"]:
        Rm = X[name][w]
        if not Rm:
            continue
        F = np.array([[list(map(int, f.split("/"))) for f in r["free_at_start"].split(" | ")] for r in Rm])  # seed, task, layer
        tot = F.sum(2)
        x = np.arange(1, F.shape[1] + 1)
        ax.plot(x, 100 * tot.mean(0) / N, color=COL[name], ls=DASH.get(name, "-"), label=L(name))
        md.append(f"| {L(name)} | " + " / ".join(f"{tot[:, k - 1].mean():.0f}" for k in (5, 10, 19)) + " | " +
                  " / ".join(f"{F[:, k - 1, 2].mean():.0f}" for k in (5, 10, 19)) + " |")
    ax.set_ylim(0, None)
    ax.set_xlabel("task")
    ax.set_ylabel(f"free when the task starts\n(% of all {N} hidden neurons)")
    ax.set_title("(b) neurons handed to each new task", loc="left")
    ax.legend(loc="upper right", handlelength=2.2)
    ax.set_xticks(range(1, 20, 3))
    fig.tight_layout(w_pad=2.0)
    fig.savefig(f"{d}/figures/x3_recycling.pdf")
    fig.savefig(f"{d}/figures/x3_recycling.png", dpi=200)
    md.append("")



def x3_tradeoff(d, md):
    """ACC vs forgetting (-BWT) at width 1/4: each method's knob traced as a line (mean ± std over seeds)."""
    w = 0.25
    def agg(R, key):
        by = defaultdict(list)
        for r in R:
            by[float(r[key])].append(r)
        out = []
        for k in sorted(by):
            rs = by[k]
            a, b = ms([float(r["ACC"]) for r in rs]), ms([-float(r["BWT"]) for r in rs])
            out.append((k, b[0], a[0], b[1], a[1], len(rs)))
        return out
    M = [r for r in rows(f"{d}/runs/x3_width/merge/w{w}_s*.csv") + rows(f"{d}/runs/x3_tradeoff/merge/w{w}_s*.csv") if "budget=group" not in r["config"]]
    series = [("M", agg(M, "tau"), "τ"),
              ("GPM", agg(rows(f"{d}/runs/x3_width/gpm/w{w}_s*.csv") + rows(f"{d}/runs/x3_tradeoff/gpm/w{w}_s*.csv"), "energy"), "η"),
              ("EWC", agg(rows(f"{d}/runs/x3_width/ewc/w{w}_s*.csv"), "energy"), "λ")]
    singles = [("merge (ours), lifetime budget", rows(f"{d}/runs/x3_tradeoff/merge_life/w{w}_s*.csv"), COL["M"], "D"),
               ("Eidetic", rows(f"{d}/runs/x3_width/eidetic/w{w}_s*.csv"), COL["Eidetic"], "o"),
               ("M-cur", rows(f"{d}/runs/x3_width/merge_cur/w{w}_s*.csv"), COL["M-cur"], "s"),
               ("CLNP", rows(f"{d}/runs/x3_width/clnp/w{w}_s*.csv"), COL["CLNP"], "o")]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    md.append(f"## X3c: accuracy vs forgetting at width {WLAB[w]} (mean ± std over seeds)\n")
    md.append("| method | knob | n | ACC | forgetting (-BWT) | LA |")
    md.append("|---|---|---|---|---|---|")
    for name, pts, kn in series:
        if not pts:
            continue
        YLO = 0.66
        shown = [p for p in pts if p[2] >= YLO]
        xs, ys = [p[1] for p in shown], [p[2] for p in shown]
        ax.errorbar(xs, ys, xerr=[p[3] for p in shown], yerr=[p[4] for p in shown], color=COL[name], marker="o", ms=4,
                    lw=1.8, elinewidth=0.8, capsize=0, label=L(name) + f" (sweep {kn})")
        for p in (shown[0], shown[-1]):      # label only the ends of each sweep
            ax.annotate(f"{kn} = {p[0]:g}", (p[1], p[2]), xytext=(5, -3), textcoords="offset points", fontsize=6.5,
                        color=TXT2, va="top")
        for p in pts:
            if p[2] < YLO:                   # off-scale point: arrow at the bottom edge
                ax.annotate(f"{kn} = {p[0]:g}: ACC {p[2]:.2f} ↓", (p[1], YLO + 0.004), fontsize=6.5, color=TXT2,
                            ha="center", va="bottom")
        RR = {"M": M, "GPM": rows(f"{d}/runs/x3_width/gpm/w{w}_s*.csv") + rows(f"{d}/runs/x3_tradeoff/gpm/w{w}_s*.csv"),
              "EWC": rows(f"{d}/runs/x3_width/ewc/w{w}_s*.csv")}[name]
        key = "tau" if name == "M" else "energy"
        for p in pts:
            la = ms([float(r["LA"]) for r in RR if float(r[key]) == p[0]])
            md.append(f"| {L(name)} | {kn} = {p[0]:g} | {p[5]} | {p[2]:.3f} ± {p[4]:.3f} | {p[1]:.3f} ± {p[3]:.3f} | "
                      f"{la[0]:.3f} |")
    for name, R, c, mk in singles:
        if not R:
            continue
        a, b, la = ms([float(r["ACC"]) for r in R]), ms([-float(r["BWT"]) for r in R]), ms([float(r["LA"]) for r in R])
        ax.errorbar([b[0]], [a[0]], xerr=[b[1]], yerr=[a[1]], color=c, marker=mk, ms=6 if mk == "D" else 5,
                    ls="none", mfc=c if mk != "s" else "white", label=L(name))
        md.append(f"| {L(name)} | -- | {a[2]} | {a[0]:.3f} ± {a[1]:.3f} | {b[0]:.3f} ± {b[1]:.3f} | {la[0]:.3f} |")
    ax.set_ylim(0.66, 0.82)
    ax.set_xlabel("forgetting (−BWT): accuracy lost by old tasks")
    ax.set_ylabel("ACC after 20 tasks")
    ax.set_title(f"accuracy vs forgetting, width {WLAB[w]} ({'-'.join(str(int(n * w)) for n in FULL)})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{d}/figures/x3_tradeoff.pdf")
    fig.savefig(f"{d}/figures/x3_tradeoff.png", dpi=200)
    md.append("")
