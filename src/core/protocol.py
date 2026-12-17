"""Task-incremental evaluation protocol: drives a Learner through a task sequence and scores it.

R[t, j] = test accuracy on task j right after training task t, A[t, j] = the same after finalize_task(t).
  ACC = mean_j R[T-1, j]          BWT = mean_{j<T-1} (R[T-1, j] - R[j, j])          LA = mean_t R[t, t]
  merge_drop = mean (A[t, j] - R[t, j])           change caused by finalize_task (merging, pruning, ...)
  train_drop = mean (R[t, j] - A[t-1, j]), j < t  change of old tasks caused by training the new one
"""

import numpy as np
import torch

from core.training import acc

N_DIAG = 2048   # held-out (test) inputs per task used only to *measure* damage, never by a method


class Probe:
    """Held-out access for diagnostics only (predicted vs measured damage). Learners must never train on it."""

    def __init__(self, tasks, R=None):
        self.tasks, self.R = tasks, R

    def inputs(self, u):
        return self.tasks[u]["test"][0][:N_DIAG]

    @torch.no_grad()
    def logits(self, net, u):
        net.eval()
        return net(self.inputs(u), u).double()

    def acc(self, net, u):
        return acc(net, self.tasks[u]["test"], u)


def run_sequence(learner, tasks, verbose=True):
    """Run the whole sequence; returns one result row (learner.config() + run columns + metrics + per-round logs)."""
    net, T = learner.net, len(tasks)
    R = np.full((T, T), np.nan)
    A = np.full((T, T), np.nan)
    probe = Probe(tasks, R)
    logs, leaks = {}, []

    def add(entries):
        for k, v in (entries or {}).items():
            logs.setdefault(k, []).append(v)

    tag = " ".join(f"{v}" for v in learner.config().values())
    for t, task in enumerate(tasks):
        add(learner.train_task(t, task))
        for j in range(t + 1):
            R[t, j] = acc(net, tasks[j]["test"], j)
            if learner.exact_protection and j < t and abs(R[t, j] - A[t - 1, j]) > 1e-9:
                leaks.append(f"t{t}j{j}")
        if verbose:
            print(f"    [{tag} seed {learner.run.seed}] task {t}: just learned {R[t, t]:.3f}, "
                  f"mean old {np.mean(R[t, :t]) if t else float('nan'):.3f}", flush=True)
        if t == T - 1:
            break
        add(learner.finalize_task(t, task, probe))
        for j in range(t + 1):
            A[t, j] = acc(net, tasks[j]["test"], j)
    if leaks:
        print(f"  WARNING: exact protection, but old-task accuracy changed during training at {leaks}", flush=True)
    row = {"bench": learner.run.bench, **learner.config(), "seed": learner.run.seed,
           "width": net.layers[0].out_features,
           "ACC": R[-1].mean(), "BWT": np.mean([R[-1, j] - R[j, j] for j in range(T - 1)]), "LA": np.mean(np.diag(R)),
           "merge_drop": np.nanmean([A[t, j] - R[t, j] for t in range(T - 1) for j in range(t + 1)]),
           "train_drop": np.nanmean([R[t, j] - A[t - 1, j] for t in range(1, T) for j in range(t)]),
           "final_accs": " ".join(f"{a:.3f}" for a in R[-1]),
           "just_learned": " ".join(f"{a:.3f}" for a in np.diag(R)),
           "acc_matrix": ";".join(" ".join(f"{a:.4f}" for a in R[t, :t + 1]) for t in range(T))}
    row.update({k: " | ".join(v) for k, v in logs.items()})
    row.update(learner.summary())
    return row
