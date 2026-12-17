"""Every figure and table of the document (src/plots), from results/runs/: results/figures/*.{pdf,png},
results/tables.md and docs/figs/replace_toy.pdf. Missing results only skip the figures that need them.

Usage: python scripts/make_figures.py [--dir results] [--toy-out docs/figs/replace_toy.pdf]
"""

import argparse

import _bootstrap  # noqa: F401

from core.utils import project_path
from plots import make_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results", help="runs/ in, figures/ and tables.md out")
    p.add_argument("--toy-out", default="docs/figs/replace_toy.pdf", help="'' to skip the toy figure")
    a = p.parse_args()
    print(make_all(str(project_path(a.dir)), str(project_path(a.toy_out)) if a.toy_out else None))


if __name__ == "__main__":
    main()
