"""X1: compensated merging vs the strongest pruning baselines, one task pair.

2-task Split-FashionMNIST (task A = classes 0-4, 10 epochs, trunk 784-1024-512-256), data.benchmarks.task_pair.
After task A, capacity is freed with every method below, and we record per point: the fraction of hidden neurons
freed (total and per layer), task-A test accuracy, and the end-to-end relative logit change on task-A test data,
E||dlogit||^2 / E||logit - E logit||^2 (the "E||dz||^2" axis). Freed neurons can be recycled by task B under the
connectivity rule, so the freed fraction is the capacity available to later tasks.

  multi / bias / prune  (budgeted rungs) method.fold.free_layer under a per-layer budget tau, bottom-up, with
                        the statistics of the upper layers re-measured after a lower layer is merged (task-A training
                        inputs). Sweep tau. multi = least-squares fold onto all kept neurons,
                        bias = replace by the mean, prune = replace by 0 (all with the exact cost and greedy order).
  clnp                  CLNP (Golkar et al. 2019): task A trained with an L1 penalty, then the neurons with the
                        lowest mean activation are pruned (one global threshold, swept; CLNP picks the largest
                        threshold within a validation-accuracy margin, i.e. a point on this curve). Two penalties:
                        clnpw = L1 on the trunk weights (as in the paper), clnpa = L1 on the activations. Also multi
                        on the same L1-trained networks (<name>_net+multi): does sparsity training help merging too?
  eidetic               Eidetic-style (Dronen & Balestriero 2025): iterative structured pruning of 10 % of the
                        remaining neurons per layer by ||w_out||^2 E[h^2], one fine-tuning epoch after each step,
                        until the training accuracy is more than `margin` below the start; margin swept.

Usage: python scripts/run_pair.py [--seeds 0 1 2] [--parts rungs clnp eidetic]
"""

import argparse
import copy

import _bootstrap  # noqa: F401
import torch

from baselines.pruning import eidetic_prune
from core.nets import SeqNet
from core.protocol import Probe
from core.results import read_rows, write_rows
from core.training import acc, train_projected
from core.utils import get_device, project_path, set_seed
from data.benchmarks import task_pair
from method.damage import rel_change
from method.fold import free_layer
from method.ownership import new_owners, out_columns, train_free
from method.stats import StatSource, forward_to

N_REC = 16384   # task-A training inputs for the statistics (more than in the sequences: one task only)

TAUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
L1S = {"clnpa": [3e-5, 1e-4, 3e-4, 1e-3], "clnpw": [1e-6, 3e-6, 1e-5, 3e-5]}
QUANTS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 0.95, 0.98]
MARGINS = [0.0025, 0.005, 0.01, 0.02, 0.05]


def point(net, owners, tasks, Z0, a0, method, param, seed, base_acc):
    Z1 = Probe(tasks).logits(net, 0)
    freed = [int((o < 0).sum()) for o in owners]
    n = sum(o.shape[0] for o in owners)
    a = acc(net, tasks[0]["test"], 0)
    return {"seed": seed, "method": method, "param": param, "frac_freed": sum(freed) / n,
            "freed": "/".join(map(str, freed)), "acc_A": a, "drop_self": a0 - a, "drop_std": base_acc - a,
            "acc_before": a0, "logit_rel": rel_change(Z1, Z0)}


def budgeted(net0, tasks, rung, tau):
    net = copy.deepcopy(net0)
    owners = new_owners(net)
    src = StatSource("oracle", tasks, N_REC)   # oracle on task A = re-measure after each lower-layer merge
    src.record(net, 0)
    for l in range(3):
        free_layer(net, l, 0, owners, src, tau, rung)
        src.invalidate(from_k=l + 2)
    return net, owners


@torch.no_grad()
def clnp_prune(net0, tasks, q):
    """Prune the neurons whose mean task-A activation is below the q-quantile of all hidden neurons' means."""
    net = copy.deepcopy(net0)
    X = tasks[0]["train"][0][:N_REC]
    means = [forward_to(net, X, l + 1).mean(0) for l in range(3)]
    thr = torch.quantile(torch.cat(means), q)
    owners = []
    for l, m in enumerate(means):
        pr = m <= thr
        if l == 2 and pr.all():
            pr[m.argmax()] = False
        for Wo, _ in out_columns(net, l, 0):
            Wo[:, pr] = 0
        owners.append(torch.where(pr, -1, 0).long())
    return net, owners


def train_A(tasks, seed, epochs, l1, device, l1w=0.0):
    set_seed(seed)
    net = SeqNet([5, 5]).to(device)
    owners = new_owners(net)
    if l1 == 0 and l1w == 0:
        train_projected(net, [*net.layers.parameters(), *net.heads[0].parameters()], tasks[0]["train"], 0, epochs,
                        seed, [], [])
    else:
        for o in owners:
            o.fill_(-1)
        train_free(net, owners, tasks[0], 0, epochs, seed, l1=l1, l1w=l1w)
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--parts", nargs="+", default=["rungs", "clnp", "eidetic"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--out", default="results/final/x1_pair.csv")
    args = p.parse_args()
    device = get_device()
    tasks = task_pair(device)
    out = project_path(args.out)
    rows = read_rows([args.out])
    done = {(int(r["seed"]), r["method"], r["param"]) for r in rows}
    for seed in args.seeds:
        net = train_A(tasks, seed, args.epochs, 0.0, device)
        base = acc(net, tasks[0]["test"], 0)
        Z0 = Probe(tasks).logits(net, 0)
        print(f"seed {seed}: task A {base:.4f}", flush=True)

        def add(r):
            rows.append(r)
            print(f"  {r['method']:16s} {r['param']:>8s}: freed {r['frac_freed']:.3f} ({r['freed']}) acc A "
                  f"{r['acc_A']:.4f} drop {r['drop_std']:+.4f} (self {r['drop_self']:+.4f}) logit_rel "
                  f"{r['logit_rel']:.2e}", flush=True)
            write_rows(out, rows)

        if "rungs" in args.parts:
            for rung in ("multi", "bias", "prune"):
                for tau in TAUS:
                    if (seed, rung, f"{tau:g}") in done:
                        continue
                    n2, ow = budgeted(net, tasks, rung, tau)
                    add(point(n2, ow, tasks, Z0, base, rung, f"{tau:g}", seed, base))
        if "eidetic" in args.parts:
            for m in MARGINS:
                if (seed, "eidetic", f"{m:g}") in done:
                    continue
                n2 = copy.deepcopy(net)
                ow = new_owners(n2)
                eidetic_prune(n2, ow, tasks[0], 0, m, step=0.05, ft_epochs=1, seed=seed)
                add(point(n2, ow, tasks, Z0, base, "eidetic", f"{m:g}", seed, base))
        if "clnp" in args.parts:
            for name, coefs in L1S.items():
                for l1 in coefs:
                    todo = [q for q in QUANTS if (seed, f"{name}@{l1:g}", f"{q:g}") not in done]
                    todo_m = [tau for tau in TAUS if (seed, f"{name}_net+multi@{l1:g}", f"{tau:g}") not in done]
                    if not todo and not todo_m:
                        continue
                    kw = {"l1": l1} if name == "clnpa" else {"l1": 0.0, "l1w": l1}
                    nl = train_A(tasks, seed, args.epochs, device=device, **kw)
                    a_l1 = acc(nl, tasks[0]["test"], 0)
                    Zl = Probe(tasks).logits(nl, 0)
                    print(f"  {name} {l1:g}: task A {a_l1:.4f}", flush=True)
                    for q in todo:
                        n2, ow = clnp_prune(nl, tasks, q)
                        add(point(n2, ow, tasks, Zl, a_l1, f"{name}@{l1:g}", f"{q:g}", seed, base))
                    for tau in todo_m:
                        n2, ow = budgeted(nl, tasks, "multi", tau)
                        add(point(n2, ow, tasks, Zl, a_l1, f"{name}_net+multi@{l1:g}", f"{tau:g}", seed, base))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
