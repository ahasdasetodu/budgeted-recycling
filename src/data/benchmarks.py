"""Task-incremental benchmarks. A task is {"train": (X, y), "test": (X, y), "classes": c}, X flattened to (N, 784),
labels remapped to 0..c-1, everything kept on `device`."""

import torch

from data.fashion_mnist import load, normalised

PAIR = {"A": [0, 1, 2, 3, 4], "B": [5, 6, 7, 8, 9]}     # the one-task-pair split of the X1 experiment


def make_tasks(bench, device, n_tasks=5):
    """Task sequence.

    split     task t = classes {2t, 2t + 1}
    permuted  task t = all 10 classes under a fixed pixel permutation (task 0 = identity)
    """
    train, test = load()
    raw = {s: normalised(ds).flatten(1) for s, ds in (("train", train), ("test", test))}
    lab = {"train": train.targets, "test": test.targets}
    tasks = []
    for t in range(n_tasks):
        task = {}
        if bench == "split":
            classes = torch.tensor([2 * t, 2 * t + 1])
            for s in ("train", "test"):
                m = torch.isin(lab[s], classes)
                task[s] = (raw[s][m].to(device), (lab[s][m] - 2 * t).to(device))
            task["classes"] = 2
        else:
            perm = torch.arange(784) if t == 0 else torch.randperm(784, generator=torch.Generator().manual_seed(1000 + t))
            for s in ("train", "test"):
                task[s] = (raw[s][:, perm].to(device), lab[s].to(device))
            task["classes"] = 10
        tasks.append(task)
    return tasks


def task_pair(device):
    """Two tasks: A = classes 0-4, B = classes 5-9, labels remapped to 0-4."""
    train, test = load()
    data = {}
    for split, ds in (("train", train), ("test", test)):
        X, y = normalised(ds), ds.targets
        for k, classes in PAIR.items():
            mask = torch.isin(y, torch.tensor(classes))
            remap = torch.full((10,), -1, dtype=torch.long)
            remap[classes] = torch.arange(len(classes))
            data[(k, split)] = (X[mask].to(device).flatten(1), remap[y[mask]].to(device))
    return [{"train": data[(k, "train")], "test": data[(k, "test")], "classes": 5} for k in PAIR]
