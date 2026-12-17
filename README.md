# Recycling redundant neurons for continual learning

After each task, neurons whose activity the rest of the layer can already predict are re-routed through the neurons
that stay (a least-squares fold into the next layer, chosen under a closed-form damage budget) and handed to the next
task. Old neurons and heads are frozen, so the merge step is the only place old tasks can be hurt, and its damage is
known in advance. The idea and the experiments are written up in `docs/cl_idea.tex` (`cl_idea.pdf`).

Setting: task-incremental Permuted FashionMNIST (20 tasks) and one Split-FashionMNIST task pair (X1), an MLP trunk with
one head per task.

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With an NVIDIA GPU, install the CUDA build of PyTorch first (<https://pytorch.org/get-started/locally/>). Everything
also runs on the CPU, just slower. Check that it works with `python -m pytest`.

Scripts run as `python scripts/<name>.py` (they put `src/` on the path themselves; nothing is installed); `--help`
lists the options and the docstring at the top of each script describes it. FashionMNIST is downloaded to `data/` on
first use.

## Reproducing the document

```bash
bash scripts/run_experiments.sh [workers]       # every experiment, then all figures; tail -f results/logs/progress.log
DRY=1 bash scripts/run_experiments.sh           # list the jobs and which would run
python scripts/make_figures.py                  # only the figures and tables (results/figures/, results/tables.md)
cd docs && latexmk -pdf cl_idea.tex             # the document
```

One job = one CSV under `results/runs/`, with its log at the same path under `results/logs/`. Jobs whose CSV exists
are skipped, so rerunning resumes, and deleting a CSV reruns its job. Single runs (without `--out` they go to
`results/runs/scratch/`, which git ignores):

```bash
python scripts/run_sequence.py --method merge --tau 3e-4 --refresh-current --seeds 0 --out results/runs/scratch/try.csv
python scripts/run_sequence.py --method gpm --energy 0.9 0.97 --width 0.25               # lists are swept
python scripts/run_pair.py --seeds 0                                                              # X1, one task pair
```

`--method` is one of merge, clnp, eidetic, gpm, ewc; `--help` lists the options of each.

```
results/runs/x1_pair/        s<seed>.csv, clnp_fine.csv                one task pair: re-route vs delete
results/runs/x2_damage/      tau<tau>_s<seed>[_diag].csv, lifetime_*   predicted vs measured damage
results/runs/x3_width/       <method>/w<width>_s<seed>.csv             every method at widths 1 .. 1/8
results/runs/x3_tradeoff/    <method>/w0.25_s<seed>.csv                ACC vs BWT sweeps at width 1/4
results/logs/                the same tree, one .log per CSV, plus progress.log
                             (runs/ and logs/ are not in git; only figures/ and tables.md are)
results/figures/, results/tables.md
```

The budget-split idea of the document's last section (one forgetting budget shared by merging and projection) is
parked on the branch `pilot-budget-split`: its spec, `SplitLearner` and the single-seed pilot results.

## Code layout

Every method is a `Learner` (`src/core/learner.py`) with two hooks, `train_task(t, task)` and
`finalize_task(t, task, probe)`. `run_sequence` (`src/core/protocol.py`) drives it through the task sequence and does
all the scoring (accuracy matrix, ACC / BWT / LA), so every method, ours or a baseline, is measured by the same code.
An official implementation of a baseline would be one more adapter `Learner`.

```
src/core/        Learner interface, evaluation protocol, network, training loop, result CSVs, utils
src/data/        FashionMNIST loading, the permuted sequence and the X1 task pair
src/method/      ours: statistics, neuron ownership + masked training, greedy selection under a budget,
                 the fold, damage diagnostics, MergeLearner
src/baselines/   GPM, EWC, CLNP and Eidetic as Learners
src/plots/       every figure and tables.md (one module per claim X1-X3, shared style, the toy figure)
scripts/         run_sequence.py, run_pair.py, make_figures.py, run_experiments.sh
tests/           merge correctness tests
results/         runs/ (CSVs), logs/, figures/, tables.md behind cl_idea
docs/            cl_idea.tex, bibliography, literature check
```
