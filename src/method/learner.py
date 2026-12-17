"""MergeLearner: after every task, free redundant neurons of every hidden layer (bottom-up) by re-routing them through
the neurons that stay, under a damage budget computed from stored statistics; the freed neurons learn the next task."""

from dataclasses import dataclass

from core.learner import Learner
from core.training import train_projected
from method.damage import layer_damage, out_snapshot, rel_change
from method.fold import free_layer
from method.ownership import counts, new_owners, reader_sets, train_free
from method.stats import N_REC, StatSource

# Settings that appear in the `config` string of a result row when they differ from these defaults
# (the string format is kept from the exploration code, so old and new CSVs line up).
CONFIG_DEFAULTS = dict(rung="multi", budget="layer", gamma=1.0, l1w=0.0, margin=0.01, step=0.05, ft_epochs=1,
                       refresh=False, cur_only=False)


def config_string(**opts):
    """'oneway:stored:inf' plus '|key=value' for every setting that differs from CONFIG_DEFAULTS."""
    parts = [f"{k}={opts[k]}" for k, d in CONFIG_DEFAULTS.items() if k in opts and opts[k] != d]
    return "oneway:stored:inf" + (("|" + "|".join(parts)) if parts else "")


@dataclass
class MergeConfig:
    tau: float = 3e-4           # damage budget, relative to the signal the next layer receives
    budget: str = "layer"       # layer: one cap per layer and round | group: lifetime allowance tau * gamma^age
    gamma: float = 1.0
    refresh: bool = False       # re-record the current task's statistics above a layer after merging it
    cur_only: bool = False      # M-cur ablation: free only the current task's neurons
    diag: bool = False          # log predicted vs measured damage (diag_rows)
    n_rec: int = N_REC          # training inputs per task for the statistics


class MergeLearner(Learner):
    exact_protection = True

    def __init__(self, run, tasks, device, cfg: MergeConfig):
        super().__init__(run, tasks, device)
        self.cfg = cfg
        self.owners = new_owners(self.net)
        self.src = StatSource("stored", tasks, cfg.n_rec)
        self.diag_rows, self.ref_logits, self.cum_pred = [], {}, {}

    def config(self):
        c = self.cfg
        return {"config": config_string(budget=c.budget, gamma=c.gamma, refresh=c.refresh, cur_only=c.cur_only),
                "tau": c.tau}

    def train_task(self, t, task):
        net, seed, epochs = self.net, self.run.seed, self.run.epochs
        if t == 0:
            train_projected(net, [*net.layers.parameters(), *net.heads[0].parameters()], task["train"], 0, epochs,
                            seed * 100, [], [])
            return {}
        log = {"free_at_start": counts(o < 0 for o in self.owners)}
        train_free(net, self.owners, task, t, epochs, seed * 100 + t)
        self.src.invalidate()
        return log

    def finalize_task(self, t, task, probe):
        net, c, src = self.net, self.cfg, self.src
        src.record(net, t)
        src.invalidate()
        Rs, lg0, before, per_layer = None, None, None, []
        if c.diag:
            self.ref_logits[t] = probe.logits(net, t)
            self.cum_pred[t] = 0.0
            Rs = reader_sets(net, self.owners, t)
            lg0 = {u: probe.logits(net, u) for u in range(t + 1)}
        spent, fold_old, fold_new = [], [], []
        for l in range(3):
            if c.diag:
                before = out_snapshot(net, l, t)
            e, fo, fn = free_layer(net, l, t, self.owners, src, c.tau, "multi", c.budget, c.gamma, c.cur_only)
            if c.refresh and l < 2:
                src.refresh(net, t, l + 2)
            if c.diag:
                per_layer.append(layer_damage(net, l, t, Rs[l + 1] if l < 2 else None, before, src, probe))
            src.invalidate(from_k=l + 2)
            spent.append(f"{e:.4f}")
            fold_old.append(str(fo))
            fold_new.append(f"{fn:.2f}")
        if c.diag:
            self._diag(t, probe, per_layer, lg0)
        return {"used_after_merge": counts(o >= 0 for o in self.owners),
                "freed_old:newer_mass": "/".join(fold_old) + ":" + "/".join(fold_new),
                "rel_err_left": "/".join(spent)}

    def _diag(self, t, probe, per_layer, lg0):
        base = dict(bench=self.run.bench, config=self.config()["config"], tau=self.cfg.tau, seed=self.run.seed, round=t)
        R = probe.R
        for u in range(t + 1):
            pred_e2e = 0.0
            for l, dmg in enumerate(per_layer):
                if u in dmg:
                    pred_e2e += dmg[u][0]
                    self.diag_rows.append(dict(base, task=u, layer=l, pred=dmg[u][0], meas=dmg[u][1]))
            lg1 = probe.logits(self.net, u)
            a = probe.acc(self.net, u)
            self.cum_pred[u] += pred_e2e
            self.diag_rows.append(dict(base, task=u, layer="e2e", pred=pred_e2e, meas=rel_change(lg1, lg0[u]),
                                       acc_drop=R[t, u] - a, cum_pred=self.cum_pred[u],
                                       cum_meas=rel_change(lg1, self.ref_logits[u]), cum_acc_drop=R[u, u] - a))
