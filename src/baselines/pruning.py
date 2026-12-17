"""Pruning baselines on the same recycling framework (method.ownership) as the merge method: after every task they
free capacity only among the neurons just trained for it, without compensation.

  CLNP     (Golkar et al. 2019) task t trained with an L1 weight penalty on its rows; then, per layer bottom-up, prune
           the task-t neurons with the lowest mean activation on task-t training data, as many as keep the task-t
           (training-subset) accuracy within `margin` of its value before pruning (binary search).
  Eidetic  (Eidetic-style, after Dronen & Balestriero 2025) iterative structured pruning of the task-t neurons by the
           score ||outgoing column||^2 E[h^2], a fraction `step` of the remaining ones in every layer, `ft_epochs` of
           retraining of the remaining task-t neurons and head after each step, until the training accuracy drops
           more than `margin` below the best seen; the last step is then undone.
"""

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from core.learner import Learner
from core.training import train_projected
from method.learner import config_string
from method.ownership import counts, new_owners, out_columns, train_free
from method.stats import forward_to


@dataclass
class CLNPConfig:
    l1w: float = 0.0            # L1 weight penalty while training (the final runs use 1e-5)
    margin: float = 0.01        # allowed task-t training-accuracy drop


@dataclass
class EideticConfig:
    margin: float = 0.01
    step: float = 0.05          # fraction of the remaining task-t neurons pruned per iteration
    ft_epochs: int = 1          # retraining epochs after each pruning step


class _CurrentTaskPruning(Learner):
    exact_protection = True
    l1w = 0.0

    def __init__(self, run, tasks, device, cfg):
        super().__init__(run, tasks, device)
        self.cfg = cfg
        self.owners = new_owners(self.net)

    def train_task(self, t, task):
        net, seed, epochs = self.net, self.run.seed, self.run.epochs
        if t == 0:
            if self.l1w > 0:            # CLNP: task 0 trained like the others, with the L1 penalty
                for o in self.owners:
                    o.fill_(-1)
                train_free(net, self.owners, task, 0, epochs, seed * 100, l1w=self.l1w)
            else:
                train_projected(net, [*net.layers.parameters(), *net.heads[0].parameters()], task["train"], 0, epochs,
                                seed * 100, [], [])
            return {}
        log = {"free_at_start": counts(o < 0 for o in self.owners)}
        train_free(net, self.owners, task, t, epochs, seed * 100 + t, l1w=self.l1w)
        return log

    def finalize_task(self, t, task, probe):
        self.prune(t, task, self.run.seed * 100 + t)
        return {"used_after_merge": counts(o >= 0 for o in self.owners)}


class CLNPLearner(_CurrentTaskPruning):
    def __init__(self, run, tasks, device, cfg: CLNPConfig):
        super().__init__(run, tasks, device, cfg)
        self.l1w = cfg.l1w

    def config(self):
        return {"config": config_string(rung="clnp", l1w=self.cfg.l1w, margin=self.cfg.margin)}

    @torch.no_grad()
    def prune(self, t, task, seed):
        net, owners = self.net, self.owners
        Xs, ys = task["train"][0][:10000], task["train"][1][:10000]
        base = _acc_on(net, Xs, ys, t)
        for l in range(3):
            cand = (owners[l] == t).nonzero().squeeze(1)
            if len(cand) == 0:
                continue
            a = forward_to(net, Xs[:4096], l + 1).mean(0)[cand]
            order = cand[torch.argsort(a)]
            lo, hi = 0, len(order) - (1 if l == 2 else 0)               # binary search on the number pruned
            snap = [(Wo.clone(), bo.clone()) for Wo, bo in out_columns(net, l, t)]

            def apply(k):
                for (Wo, bo), (W0, b0) in zip(out_columns(net, l, t), snap):
                    Wo.copy_(W0)
                    bo.copy_(b0)
                if k:
                    _zero_out(net, l, t, order[:k])
            while lo < hi:
                mid = (lo + hi + 1) // 2
                apply(mid)
                if _acc_on(net, Xs, ys, t) >= base - self.cfg.margin:
                    lo = mid
                else:
                    hi = mid - 1
            apply(lo)
            owners[l][order[:lo]] = -1


class EideticLearner(_CurrentTaskPruning):
    def config(self):
        c = self.cfg
        return {"config": config_string(rung="eidetic", margin=c.margin, step=c.step, ft_epochs=c.ft_epochs)}

    @torch.no_grad()
    def prune(self, t, task, seed):
        eidetic_prune(self.net, self.owners, task, t, self.cfg.margin, self.cfg.step, self.cfg.ft_epochs, seed)


@torch.no_grad()
def eidetic_prune(net, owners, task, t, margin, step, ft_epochs, seed):
    X, y = task["train"]
    Xs, ys = X[:10000], y[:10000]
    base = _acc_on(net, Xs, ys, t)
    g = torch.Generator().manual_seed(seed + 7)
    while True:
        snap = copy.deepcopy(net.state_dict())
        snap_own = [o.clone() for o in owners]
        pruned_any = False
        for l in range(3):
            cand = (owners[l] == t).nonzero().squeeze(1)
            k = int(math.floor(step * len(cand)))
            if l == 2:
                k = min(k, len(cand) - 1)
            if k <= 0:
                continue
            h = forward_to(net, Xs[:4096], l + 1)
            w2 = sum(Wo.double().pow(2).sum(0) for Wo, _ in out_columns(net, l, t))
            score = (w2 * h.pow(2).mean(0))[cand]
            j = cand[torch.argsort(score)[:k]]
            _zero_out(net, l, t, j)
            owners[l][j] = -1
            pruned_any = True
        if not pruned_any:
            break
        if ft_epochs > 0:
            _finetune_current(net, owners, task, t, ft_epochs, g)
        a_now = _acc_on(net, Xs, ys, t)
        if a_now < base - margin:
            net.load_state_dict(snap)
            for o, s in zip(owners, snap_own):
                o.copy_(s)
            break
        base = max(base, a_now)


@torch.no_grad()
def _acc_on(net, X, y, t):
    net.eval()
    return sum((net(X[i:i + 4096], t).argmax(1) == y[i:i + 4096]).sum().item() for i in range(0, len(y), 4096)) / len(y)


@torch.no_grad()
def _zero_out(net, l, t, j):
    for Wo, _ in out_columns(net, l, t):
        Wo[:, j] = 0


def _finetune_current(net, owners, task, t, epochs, g, lr=1e-3, bs=256):
    """Fine-tune the remaining task-t neurons and head t; every other weight (and every pruned column) stays fixed."""
    with torch.enable_grad():
        masks = []
        for l, layer in enumerate(net.layers):
            m = (owners[l] == t)[:, None].expand_as(layer.weight).clone()
            if l > 0:
                m &= (owners[l - 1] >= 0)[None, :]                       # pruned inputs stay disconnected
            masks.append((m, owners[l] == t, layer.weight.detach().clone(), layer.bias.detach().clone()))
        hm = (owners[2] >= 0)[None, :].expand_as(net.heads[t].weight)
        h0 = net.heads[t].weight.detach().clone()
        opt = torch.optim.Adam([*net.layers.parameters(), *net.heads[t].parameters()], lr=lr)
        X, y = task["train"]
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(y), generator=g).to(y.device)
            for i in range(0, len(y), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                F.cross_entropy(net(X[idx], t), y[idx]).backward()
                opt.step()
                with torch.no_grad():
                    for layer, (m, rb, W0, b0) in zip(net.layers, masks):
                        layer.weight.copy_(torch.where(m, layer.weight, W0))
                        layer.bias.copy_(torch.where(rb, layer.bias, b0))
                    net.heads[t].weight.copy_(torch.where(hm, net.heads[t].weight, h0))
