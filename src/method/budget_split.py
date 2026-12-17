"""Pilot (docs/"One forgetting budget ..."): one per-task forgetting budget, split between merging (share rho) and
projected training of old neurons.

Every old task r has a cumulative cap on its EXACT damage at every reader level L (0-2: the rows of trunk layer L
owned by tasks <= r, 3: head r):

    delta_r^L = tr(D M_r D^T) / sigma_r^L,   D = [W|b]_now[R_r] - [W|b]_{end of r}[R_r]

M_r is the augmented uncentred second moment [h; 1][h; 1]^T of the layer input on task r's training inputs (stored when
r ends), sigma_r^L = tr(W C_r W^T) its signal (centred, as tau). D is the whole change since task r ended (merges,
compensation, projected training), so the damage is exact on the stored inputs. The cap grows with r's age
a = (rounds since r ended) - 1:

    cap_r = tau * (1 + gamma + ... + gamma^a)   ->   lifetime cap tau / (1 - gamma)

so unused allowance carries over. Each round (after task t, before task t+1):

  1. merge (rho > 0), bottom layer up, with the reader-set groups of method.fold: group g may spend
     rho * min_{u in g} headroom_u, headroom_u = cap_u - delta_u at the level the fold changes. (The selector's
     cost_g / E_g is relative to the group's mixture energy, not per task, so this is an approximation; the exact
     damage is measured afterwards and any overshoot is logged as a merge violation.)
  2. train task t+1: freed rows and head t+1 freely; if rho < 1, old rows too, as a change dW from the round start,
     masked to their existing nonzero pattern (read rule) and projected away from the top-eps-energy directions of the
     pooled moment sum_{r=s}^{t} M_r (rows owned by s). Every check_every steps and at the end the old rows' dW is
     rescaled per layer by the closed-form largest c in [0, 1] with delta_r(D_prev + c dW) <= cap_r for every r.

rho = 1: merge only (old rows frozen), with the exact cumulative budget. rho = 0: no merging, every task trains its
head and the projected old rows: GPM with an exact damage budget.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.learner import Learner
from core.training import train_projected
from method.fold import fold, plan_layer
from method.ownership import new_owners
from method.selection import Selector, forward_select
from method.stats import N_REC, StatSource


@dataclass
class SplitConfig:
    rho: float = 0.5            # share of each round's headroom spent on merging (1 = merge only, 0 = projection only)
    tau: float = 1e-3
    gamma: float = 0.8
    eps: float = 0.97           # projection energy threshold for old rows (0 = no projection, rescale only)
    check_every: int = 50       # steps between rescales while training
    n_rec: int = N_REC


def aug_moment(N, S1, S2):
    d = len(S1)
    M = torch.empty(d + 1, d + 1, dtype=torch.float64, device=S1.device)
    M[:d, :d], M[:d, d], M[d, :d], M[d, d] = S2 / N, S1 / N, S1 / N, 1.0
    return M


def wa(lin):
    return torch.cat([lin.weight, lin.bias[:, None]], 1)


class Ledger:
    """Per old task r and reader level L: snapshot of the weights when r ended, M_r, sigma_r, and the cap schedule."""

    def __init__(self, tau, gamma):
        self.tau, self.gamma = tau, gamma
        self.snap, self.M, self.sigma = {}, {}, {}

    @torch.no_grad()
    def record(self, net, src, r):
        for L in range(4):
            N, S1, S2 = src.rec[r][L]
            M = aug_moment(N, S1, S2)
            W = wa(net.layers[L] if L < 3 else net.heads[r]).double().clone()
            mu = S1 / N
            C = S2 / N - torch.outer(mu, mu)
            self.snap[(r, L)], self.M[(r, L)] = W, M
            self.sigma[(r, L)] = max(((W[:, :-1] @ C) * W[:, :-1]).sum().item(), 1e-30)

    def cap(self, r, t):
        """Relative cap of task r during the round that follows task t (r <= t)."""
        a = t - r
        if self.gamma == 1.0:
            return self.tau * (a + 1)
        return self.tau * (1 - self.gamma ** (a + 1)) / (1 - self.gamma)

    @staticmethod
    def rows(owner, r, L):
        if L == 3:
            return None
        o = owner[L]
        return (o >= 0) & (o <= r)

    @torch.no_grad()
    def delta(self, net, owner, r, L):
        W = wa(net.layers[L] if L < 3 else net.heads[r]).double()
        D = W - self.snap[(r, L)]
        R = self.rows(owner, r, L)
        if R is not None:
            D = D[R]
        return ((D @ self.M[(r, L)]) * D).sum().item() / self.sigma[(r, L)]


@torch.no_grad()
def merge_layer(net, l, t, owner, src, ledger, rho):
    """Free the redundant neurons of hidden layer l; group g may spend rho * min_{u in g} headroom_u at level l+1."""
    outs, groups, Wb, C, elig, members = plan_layer(net, l, t, owner, src)
    head = {u: max(0.0, ledger.cap(u, t) - ledger.delta(net, owner, u, l + 1)) for u in range(t + 1)}
    allow = torch.tensor([rho * min(head[u] for u in g["tasks"]) for g in groups], dtype=torch.float64,
                         device=C.device)
    sel = Selector(Wb, C, elig)
    del Wb
    forward_select(sel, "group", allow)
    keep = sel.keep.clone()
    del sel
    n_free_before = int((owner[l] < 0).sum())
    fold(outs, owner[l], groups, keep, "multi", t)
    return int((owner[l] < 0).sum()) - n_free_before


@torch.no_grad()
def projectors(owner_l, t, ledger, l, eps):
    """{s: (row idx, P_s)}: P_s = I - U U^T, U the top-eps-energy eigvecs of sum_{r=s}^{t-1} M_r (level l)."""
    out = {}
    old = (owner_l >= 0) & (owner_l < t)
    for s in owner_l[old].unique().tolist():
        idx = (owner_l == s).nonzero().squeeze(1)
        if eps <= 0:
            out[s] = (idx, None)
            continue
        M = sum(ledger.M[(r, l)] for r in range(s, t))
        lam, V = torch.linalg.eigh((M + M.T) / 2)
        lam, V = lam.flip(0).clamp_min(0), V.flip(1)
        frac = lam.cumsum(0) / lam.sum().clamp_min(1e-30)
        k = int((frac < eps).sum().item()) + 1
        U = V[:, :k]
        P = torch.eye(len(lam), dtype=torch.float64, device=M.device) - U @ U.T
        out[s] = (idx, P.float())
    return out


@torch.no_grad()
def rescale(net, owner, t, ledger, Wa0, old_rows, stats):
    """Largest c in [0, 1] per layer with delta_r(D_prev + c dW) <= cap_r for every old task r; dW = old rows' change
    since the round start (Wa0), D_prev = Wa0 - snapshot of r (earlier rounds + this round's merge)."""
    for L, layer in enumerate(net.layers):
        if not old_rows[L].any():
            continue
        Wn = wa(layer).double()
        dW = (Wn - Wa0[L].double()) * old_rows[L][:, None]
        c = 1.0
        for r in range(t):
            R = ledger.rows(owner, r, L)
            if not R.any():
                continue
            M, s = ledger.M[(r, L)], ledger.sigma[(r, L)]
            A = Wa0[L].double()[R] - ledger.snap[(r, L)][R]
            B = dW[R]
            AM = A @ M
            m, q, p = (AM * A).sum().item(), (AM * B).sum().item(), ((B @ M) * B).sum().item()
            a2 = ledger.cap(r, t - 1) * s
            if p <= 0 or m + 2 * q + p <= a2:
                continue
            disc = q * q - p * (m - a2)
            cr = (-q + math.sqrt(disc)) / p if disc >= 0 and m <= a2 else 0.0
            c = min(c, max(cr, 0.0))
        if c < 1.0:
            stats["n"] += 1
            stats["min_c"] = min(stats["min_c"], c)
            Wnew = (Wa0[L].double() + c * dW + (Wn - Wa0[L].double()) * (~old_rows[L])[:, None]).to(layer.weight.dtype)
            layer.weight.copy_(Wnew[:, :-1])
            layer.bias.copy_(Wnew[:, -1])


def train_split(net, owner, task, t, epochs, seed, ledger, train_old, eps, check_every, lr=1e-3, bs=256):
    dev = owner[0].device
    free = [o < 0 for o in owner]
    Wa0, masks, projs, old_rows = [], [], [], []
    with torch.no_grad():
        for l, layer in enumerate(net.layers):
            rows = free[l]
            if l > 0:
                assert layer.weight[~rows][:, free[l - 1]].abs().sum() == 0, "freed -> old must be 0"
            fresh = nn.Linear(layer.in_features, layer.out_features).to(dev)
            layer.weight[rows] = fresh.weight[rows]
            layer.bias[rows] = fresh.bias[rows]
            W0 = wa(layer).detach().clone()
            old = (owner[l] >= 0) & ~rows
            m = rows[:, None].expand_as(W0).clone()
            if train_old:
                m |= old[:, None] & (W0 != 0)                 # read rule: keep old rows' zero pattern
                m[old, -1] = True
            Wa0.append(W0)
            masks.append(m)
            old_rows.append(old if train_old else torch.zeros_like(old))
            projs.append(projectors(owner[l], t, ledger, l, eps) if train_old else {})
        for l in range(3):
            owner[l][free[l]] = t
    opt = torch.optim.Adam([*net.layers.parameters(), *net.heads[t].parameters()], lr=lr)
    X, y = task["train"]
    g = torch.Generator().manual_seed(seed)
    stats = {"n": 0, "min_c": 1.0}
    step = 0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g).to(y.device)
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(net(X[idx], t), y[idx]).backward()
            opt.step()
            step += 1
            with torch.no_grad():
                for layer, W0, m, pr in zip(net.layers, Wa0, masks, projs):
                    dW = wa(layer) - W0
                    for ridx, P in pr.values():
                        if P is not None:
                            dW[ridx] = dW[ridx] @ P
                    W = W0 + torch.where(m, dW, torch.zeros_like(dW))
                    layer.weight.copy_(W[:, :-1])
                    layer.bias.copy_(W[:, -1])
            if train_old and t > 0 and step % check_every == 0:
                rescale(net, owner, t, ledger, Wa0, old_rows, stats)
    if train_old and t > 0:
        rescale(net, owner, t, ledger, Wa0, old_rows, stats)
    return stats


class SplitLearner(Learner):
    def __init__(self, run, tasks, device, cfg: SplitConfig):
        super().__init__(run, tasks, device)
        self.cfg, self.T = cfg, len(tasks)
        self.owners = new_owners(self.net)
        self.src = StatSource("stored", tasks, cfg.n_rec)
        self.ledger = Ledger(cfg.tau, cfg.gamma)
        self.viol_merge = self.viol_train = 0

    def config(self):
        c = self.cfg
        return {"rho": c.rho, "tau": c.tau, "gamma": c.gamma, "eps": c.eps}

    def train_task(self, t, task):
        net, c, seed = self.net, self.cfg, self.run.seed
        if t == 0:
            train_projected(net, [*net.layers.parameters(), *net.heads[0].parameters()], task["train"], 0,
                            self.run.epochs, seed * 100, [], [])
            return {}
        st = train_split(net, self.owners, task, t, self.run.epochs, seed * 100 + t, self.ledger, c.rho < 1, c.eps,
                         c.check_every)
        # every old task within its cap after training (rescale guarantees this on the stored inputs)
        self.viol_train += sum(self.ledger.delta(net, self.owners, r, L) > self.ledger.cap(r, t - 1) * (1 + 1e-6) + 1e-12
                               for r in range(t) for L in range(4))
        return {"rescales": f"{st['n']}:{st['min_c']:.2f}"}

    def finalize_task(self, t, task, probe):
        net, src, ledger = self.net, self.src, self.ledger
        src.record(net, t)                           # n_rec training inputs of task t, then discarded
        src.invalidate()
        ledger.record(net, src, t)
        freed = [0, 0, 0]
        if self.cfg.rho > 0:
            for l in range(3):
                freed[l] = merge_layer(net, l, t, self.owners, src, ledger, self.cfg.rho)
                if l < 2:
                    src.refresh(net, t, l + 2)       # current task's statistics above the merged layer
                src.invalidate(from_k=l + 2)
            self.viol_merge += sum(ledger.delta(net, self.owners, r, L) > ledger.cap(r, t) * (1 + 1e-6) + 1e-12
                                   for r in range(t + 1) for L in range(4))
        return {"freed": "/".join(map(str, freed))}

    def summary(self):
        c, T = self.cfg, self.T
        ratios = [self.ledger.delta(self.net, self.owners, r, L) / (c.tau / (1 - c.gamma) if c.gamma < 1 else c.tau * T)
                  for r in range(T - 1) for L in range(4)]
        return {"viol_merge": self.viol_merge, "viol_train": self.viol_train, "max_dmg_over_lifetime_cap": max(ratios)}
