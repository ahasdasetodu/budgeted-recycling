"""Which neurons to keep: greedy selection under a damage budget.

The predicted damage of freeing a set S is the expected squared change of the next layer's input,
tr(W_S C_{S|K} W_S^T) for a least-squares fold onto the kept set K (multi), or tr(W_S X_SS W_S^T) for replacing S by
a constant (bias fold: X = covariance, prune: X = uncentred second moment).

Budgets, relative to the signal E_g = tr(W_g C_g W_g^T):
  layer  sum_g cost_g <= tau * sum_g E_g                      one cap per layer and round
  group  cost_g <= tau * gamma^age_g * E_g for every group g  lifetime: tau / (1 - gamma) per task and layer
"""

import torch


class Selector:
    """Greedy forward selection of the kept set, all reader-set groups of one layer at once (Props. 2-3).

    Wb (G, m, n): the reader columns of each group's members (zero elsewhere), C (G, n, n): each group's covariance on
    its tasks, elig (G, n): the partners a group may use. State: Cres_g = C_g conditioned on the kept set K (Schur
    complement C_{|K}), M_g = Wb_g Cres_g, cost_g = tr(Wb_g Cres_g Wb_g^T) = predicted E||dz||^2 of folding every
    non-kept member onto K. Keeping j lowers cost_g by exactly ||M_g[:, j]||^2 / Cres_g[j, j] (pivoted Cholesky)."""

    def __init__(self, Wb, C, elig):
        self.Wb, self.Cres, self.elig = Wb, C.clone(), elig
        self.M = Wb @ self.Cres
        self.E = (self.M * Wb).sum((1, 2))                                 # (G,) energies tr(W_g C_g W_g^T)
        self.cost = self.E.clone()
        self.eps = (1e-12 * C.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-30))[:, None]
        self.keep = torch.zeros(C.shape[-1], dtype=torch.bool, device=C.device)
        self.order = []

    def gains(self):
        """(G, n): decrease of cost_g if j is kept next (0 where j is not an eligible partner of g)."""
        d = self.Cres.diagonal(dim1=1, dim2=2)
        g = (self.M.pow(2).sum(1) / d.clamp_min(self.eps)).masked_fill((d <= self.eps) | ~self.elig, 0)
        g[:, self.keep] = 0
        return g

    def take(self, j):
        c = self.Cres[:, :, j].clone()                                     # (G, n)
        cj = c[:, j]
        ok = self.elig[:, j] & (cj > self.eps[:, 0])
        sc = torch.where(ok, 1 / cj, torch.zeros_like(cj))
        self.cost -= torch.where(ok, self.M[:, :, j].pow(2).sum(1) * sc, torch.zeros_like(cj))
        self.M -= (self.M[:, :, j] * sc[:, None])[:, :, None] * c[:, None, :]
        self.Cres -= (c * sc[:, None])[:, :, None] * c[:, None, :]
        self.keep[j] = True
        self.order.append(j)


def forward_select(sel, mode, allow):
    """Run sel until the budget holds. mode 'layer': sum_g cost_g <= allow * sum_g E_g, gains summed over all groups.
    mode 'group': cost_g <= allow_g * E_g for every group g (allow a (G,) tensor); only the groups still over their
    allowance count in the gain."""
    E_tot = sel.E.sum().item()

    def satisfied():
        if mode == "layer":
            return sel.cost.sum().item() <= allow * E_tot
        return bool((sel.cost <= allow * sel.E + 1e-30).all())

    while not satisfied():
        g = sel.gains()
        if mode == "group":
            g = g * (sel.cost > allow * sel.E)[:, None]
        gj, j = g.sum(0).max(0)
        if gj.item() <= 0:
            break
        sel.take(j.item())
    return sel


def drop_select(Wb, X, members, E, mode, allow, used):
    """Budgeted constant-replacement rungs: free neurons cheapest first while the exact cost stays within budget.

    The freed set S is replaced by a constant: by 0 (prune, X = uncentred second moments) or by its mean (bias fold,
    X = covariances). cost_g = tr(W_{g,S} X_g,SS W_{g,S}^T), cross terms included; the cost increase of freeing j is
    X_jj ||w_j||^2 + 2 w_j . (W_S X_{S,j}). Returns the kept mask and the per-group costs."""
    G, m, n = Wb.shape
    P = torch.zeros_like(Wb)                                               # P_g = W_{g,S} X_{g,S,:}
    w2 = Wb.pow(2).sum(1)                                                  # (G, n)
    Xd = X.diagonal(dim1=1, dim2=2)
    cost = torch.zeros(G, dtype=Wb.dtype, device=Wb.device)
    freed = torch.zeros(n, dtype=torch.bool, device=Wb.device)
    gid = members.float().argmax(0)                                        # the group of every used neuron
    E_tot = E.sum().item()
    n_used = int(used.sum())
    while n_used - int(freed.sum()) > 0:
        inc = (Xd * w2 + 2 * (Wb * P).sum(1))                              # (G, n)
        inc_j = (inc * members).sum(0).masked_fill(~used | freed, float("inf"))
        if mode == "layer":
            ok = cost.sum() + inc_j <= allow * E_tot
        else:
            ok = cost[gid] + inc_j <= (allow * E)[gid]
        inc_j = inc_j.masked_fill(~ok, float("inf"))
        v, j = inc_j.min(0)
        if not torch.isfinite(v):
            break
        j = j.item()
        g = gid[j].item()
        cost[g] += v
        P[g] += torch.outer(Wb[g, :, j], X[g, j, :])
        freed[j] = True
    return used & ~freed, cost


def group_allow(groups, t, tau, gamma):
    """Per-group allowance tau * gamma^(age of the group's oldest task): a lifetime budget of tau / (1 - gamma) per
    task and layer (gamma = 1: the same tau for every group, every round)."""
    ages = torch.tensor([t - min(g["tasks"]) for g in groups], dtype=torch.float64)
    return (tau * gamma ** ages).to(groups[0]["C"].device)
