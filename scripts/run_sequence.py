"""Run task sequences with one method and write one CSV row per run (src/core/protocol.py does the scoring).

  --method merge    ours (src/method): after every task, free redundant neurons of any task under the budget --tau
                    (--budget layer: per layer and round; group: lifetime allowance tau * gamma^age per task)
  --method clnp     CLNP: L1 weight penalty --l1w while training, prune task t's low-activation neurons (--margin)
  --method eidetic  Eidetic-style iterative pruning of task t's neurons with retraining (--margin, --step, --ft-epochs)
  --method gpm      GPM-style dense null-space projection, protected energy --energy
  --method ewc      online EWC, penalty --lam
  --method split    pilot: one per-task budget split between merging (--rho) and projected training (--eps)

Options given as lists (--tau, --energy, --lam, --rho, --eps, --seeds, --bench) are swept; options a method does not
use are ignored, and omitted ones take the method's default (its config dataclass). Runs already in --out (or in
--resume CSVs) are skipped. --diag (merge) also writes predicted vs measured damage to <out>_diag.csv.

Examples:
  python scripts/run_sequence.py --method merge --tau 3e-4 --refresh-current --seeds 0 1 2 --out results/final/m.csv
  python scripts/run_sequence.py --method gpm --energy 0.9 0.97 --width 0.25 --out results/final/gpm.csv
"""

import argparse
import itertools
import time
from dataclasses import fields

import _bootstrap  # noqa: F401

from baselines.ewc import EWCConfig, EWCLearner
from baselines.gpm import GPMConfig, GPMLearner
from baselines.pruning import CLNPConfig, CLNPLearner, EideticConfig, EideticLearner
from core.learner import RunConfig
from core.protocol import run_sequence
from core.results import read_rows, summarize, write_rows
from core.utils import get_device, project_path
from data.benchmarks import make_tasks
from method.budget_split import SplitConfig, SplitLearner
from method.learner import MergeConfig, MergeLearner

# method -> (learner, its config, the config fields swept when given as lists)
METHODS = {
    "merge": (MergeLearner, MergeConfig, ["tau"]),
    "clnp": (CLNPLearner, CLNPConfig, []),
    "eidetic": (EideticLearner, EideticConfig, []),
    "gpm": (GPMLearner, GPMConfig, ["energy"]),
    "ewc": (EWCLearner, EWCConfig, ["lam"]),
    "split": (SplitLearner, SplitConfig, ["rho", "tau", "eps"]),
}
# CLI flag -> config field, where the names differ
RENAMED = {"refresh_current": "refresh", "free_current_only": "cur_only"}


def configs(method, args):
    """Every config of the sweep: the method's dataclass defaults, overridden by the options given."""
    _, Cfg, swept = METHODS[method]
    names = {f.name for f in fields(Cfg)}
    given = {RENAMED.get(k, k): v for k, v in vars(args).items() if v is not None and v is not False}
    fixed = {k: v for k, v in given.items() if k in names and k not in swept}
    grid = {k: given[k] for k in swept if k in given}
    out = []
    for combo in itertools.product(*grid.values()):
        cfg = Cfg(**fixed, **dict(zip(grid, combo)))
        if method == "split" and cfg.rho >= 1:
            cfg.eps = 0.0                       # merge only: no projection, one run whatever --eps says
        if cfg not in out:
            out.append(cfg)
    return out


def run_key(row_or_config, bench, seed):
    return bench, int(seed), tuple((k, str(v)) for k, v in row_or_config.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--bench", nargs="+", default=["permuted"], choices=["permuted", "split"])
    p.add_argument("--n-tasks", type=int, default=20, help="permuted only (split always has 5 tasks)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--width", type=float, default=1.0, help="multiplier on the hidden widths 1024/512/256")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    g = p.add_argument_group("merge / split")
    g.add_argument("--tau", type=float, nargs="+", help="damage budget, relative to the next layer's signal")
    g.add_argument("--budget", choices=["layer", "group"], help="merge: per layer and round, or lifetime per task")
    g.add_argument("--gamma", type=float, help="lifetime budget: allowance tau * gamma^age")
    g.add_argument("--refresh-current", action="store_true",
                   help="merge: after merging layer l, re-record the current task's statistics above it")
    g.add_argument("--free-current-only", action="store_true", help="merge (M-cur ablation): free only task t's neurons")
    g.add_argument("--diag", action="store_true", help="merge: log predicted vs measured damage to <out>_diag.csv")
    g.add_argument("--rho", type=float, nargs="+", help="split: share of the headroom spent on merging")
    g.add_argument("--eps", type=float, nargs="+", help="split: projection energy for old rows (0 = rescale only)")
    g.add_argument("--check-every", type=int, help="split: training steps between rescales")
    g = p.add_argument_group("baselines")
    g.add_argument("--l1w", type=float, help="clnp: L1 weight penalty on the rows being trained")
    g.add_argument("--margin", type=float, help="clnp / eidetic: allowed task-t training accuracy drop")
    g.add_argument("--step", type=float, help="eidetic: fraction pruned per iteration")
    g.add_argument("--ft-epochs", type=int, help="eidetic: fine-tuning epochs after each pruning step")
    g.add_argument("--energy", type=float, nargs="+", help="gpm: protected fraction of the input energy")
    g.add_argument("--lam", type=float, nargs="+", help="ewc: penalty strength")
    p.add_argument("--resume", nargs="*", default=[], help="more CSVs whose finished runs are skipped")
    p.add_argument("--summarize", nargs="*", default=None, help="only print the summary of these CSVs and exit")
    p.add_argument("--out", required=False, default=None, help="result CSV (default results/<method>.csv)")
    args = p.parse_args()
    Learner = METHODS[args.method][0]
    out_rel = args.out or f"results/{args.method}.csv"
    if args.summarize is not None:
        rows = read_rows(args.summarize)
        summarize(rows, ["bench"] + [k for k in rows[0] if k in ("config", "tau", "variant", "energy", "rho", "eps")])
        return
    device = get_device()
    out = project_path(out_rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    diag_path = out.with_name(out.stem + "_diag.csv")
    rows = read_rows([out_rel])
    diag_rows = read_rows([diag_path]) if args.diag else []
    cfgs = configs(args.method, args)
    print(f"device {device}, method {args.method}, width {args.width}, {len(cfgs)} configs x {len(args.seeds)} seeds "
          f"x {len(args.bench)} benchmarks", flush=True)
    for bench in args.bench:
        tasks = make_tasks(bench, device, n_tasks=5 if bench == "split" else args.n_tasks)
        done = None
        for cfg in cfgs:
            for seed in args.seeds:
                run = RunConfig(bench=bench, n_tasks=len(tasks), epochs=args.epochs, width=args.width, seed=seed)
                learner = Learner(run, tasks, device, cfg)
                if done is None:
                    keys = list(learner.config())
                    done = {run_key({k: r.get(k, "") for k in keys}, r.get("bench", "permuted"), r["seed"])
                            for r in read_rows(args.resume) + rows}
                if run_key(learner.config(), bench, seed) in done:
                    continue
                t0 = time.time()
                r = run_sequence(learner, tasks)
                rows.append(r)
                print(f"{bench} {' '.join(f'{k} {v}' for k, v in learner.config().items())} seed {seed}: "
                      f"ACC {r['ACC']:.4f} BWT {r['BWT']:+.4f} LA {r['LA']:.4f} merge_drop {r['merge_drop']:+.4f} "
                      f"({time.time() - t0:.0f}s)\n    final [{r['final_accs']}]", flush=True)
                write_rows(out, rows)            # rewrite after every run, so partial sweeps survive
                if args.diag and getattr(learner, "diag_rows", None):
                    diag_rows += learner.diag_rows
                    write_rows(diag_path, diag_rows)
    print(f"\nwrote {out}\n")
    if rows:
        keys = [k for k in rows[0] if k in ("config", "tau", "variant", "energy", "rho", "eps")]
        summarize(rows, ["bench"] + keys, ("ACC", "BWT", "LA", "merge_drop"))


if __name__ == "__main__":
    main()
