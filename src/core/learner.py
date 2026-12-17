"""The interface every continual learner implements, ours, a baseline, or an adapter around an official implementation.

A learner owns its network and whatever state it carries between tasks (owners, statistics, Fisher, ...). The
evaluation protocol (core.protocol.run_sequence) drives it task by task and does all the scoring, so every learner is
measured by the same code:

    for t, task in enumerate(tasks):
        learner.train_task(t, task)            # learn task t from its training data only
        <accuracy on test sets 0..t>
        learner.finalize_task(t, task, probe)  # after task t, before task t+1 (not after the last task)
        <accuracy on test sets 0..t again>

Settings live in one flat dataclass per learner (and RunConfig for the run), never in argparse objects or globals,
so they can later come from a config file unchanged.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from core.nets import SeqNet, scaled_dims
from core.utils import set_seed


@dataclass
class RunConfig:
    """What is run, independent of the learner."""
    bench: str = "permuted"     # the task sequence (written to the result rows)
    n_tasks: int = 20
    epochs: int = 5
    width: float = 1.0          # multiplier on the hidden widths 1024 / 512 / 256
    seed: int = 0


class Learner(ABC):
    exact_protection = False    # True: training a new task cannot change old tasks' outputs (the protocol checks it)

    def __init__(self, run: RunConfig, tasks, device):
        self.run, self.device = run, device
        set_seed(run.seed)                      # the network is the first thing drawn from the seeded RNG
        self.net = SeqNet([tk["classes"] for tk in tasks], scaled_dims(run.width)).to(device)

    @abstractmethod
    def train_task(self, t, task) -> dict | None:
        """Learn task t from task["train"]. May return per-round log entries {column: str}."""

    def finalize_task(self, t, task, probe) -> dict | None:
        """After task t, before t+1: merge, prune, store statistics, Fisher, ... `probe` gives held-out access for
        diagnostics only. May return per-round log entries {column: str}."""
        return {}

    @abstractmethod
    def config(self) -> dict:
        """Columns that identify the run in the result CSV (besides bench, seed and width)."""

    def summary(self) -> dict:
        """Extra result columns computed at the end of the sequence."""
        return {}
