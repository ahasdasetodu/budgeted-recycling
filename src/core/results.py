"""Result CSVs: one row per run, rewritten after every run so that partial sweeps survive."""

import csv

import numpy as np

from core.utils import project_path


def read_rows(paths):
    rows = []
    for path in paths:
        path = project_path(path)
        if path.exists():
            with open(path) as fh:
                rows += list(csv.DictReader(fh))
    return rows


def write_rows(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, restval="")
        w.writeheader()
        w.writerows(rows)


def summarize(rows, by, metrics=("ACC", "BWT", "LA")):
    """Print mean ± std over seeds of `metrics` for every combination of the columns `by`."""
    keys = sorted({tuple(r.get(k, "") for k in by) for r in rows})
    for key in keys:
        rs = [r for r in rows if tuple(r.get(k, "") for k in by) == key]
        f = lambda k: f"{np.mean([float(r[k]) for r in rs]):.4f} ± {np.std([float(r[k]) for r in rs]):.4f}"
        label = "  ".join(f"{k} {v}" for k, v in zip(by, key))
        print(f"  {label}  n={len(rs)}  " + "  ".join(f"{m} {f(m)}" for m in metrics if all(r.get(m, "") != "" for r in rs)))
