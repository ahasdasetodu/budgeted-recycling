"""Freeing one hidden layer: group its neurons by reader set, select the kept set, fold the rest into the kept ones.

Neurons are grouped by their reader set R(j) (the tasks whose output depends on j). Each group is refitted on the
mixture of its tasks' statistics, and may only use partners at least as old as its oldest reader
(owner(r) <= min R), so old neurons are never folded onto newer ones.
"""

import torch

from method.ownership import groups_of, out_columns, reader_sets
from method.selection import Selector, drop_select, forward_select, group_allow

RIDGE = 1e-9   # ridge on C_KK in the least-squares fold, relative to its mean diagonal (float64 statistics)


@torch.no_grad()
def layer_groups(net, l, t, owners, src):
    """Reader-set groups of hidden layer l with their statistics on the mixture of their tasks."""
    owner = owners[l]
    n, dev = owner.shape[0], owner.device
    used = owner >= 0
    groups = []
    for members, tasks_u in groups_of(reader_sets(net, owners, t)[l], owner):
        elig = used & (owner <= min(tasks_u))
        assert not (members & ~elig).any(), "a group member is not an eligible partner of its own group"
        N, S1, S2 = src.mixture(net, tasks_u, l + 1)
        mu = S1 / N
        C = torch.zeros(n, n, dtype=torch.float64, device=dev)        # only the eligible block is ever used
        E = elig.nonzero().squeeze(1)
        C[E[:, None], E[None, :]] = S2[E][:, E] / N - torch.outer(mu[E], mu[E])
        groups.append(dict(members=members, tasks=tasks_u, mu=mu, C=C, elig=elig))
    return groups


@torch.no_grad()
def fold(outs, owner, groups, keep, rung, t):
    """Apply the merge: every used, non-kept neuron is replaced by A h_K + d (multi), by its mean (bias) or by 0
    (prune) in all its readers, and its outgoing columns are zeroed. Returns (#old neurons freed, newer fold mass)."""
    used = owner >= 0
    freed = (~keep) & used
    dev = owner.device
    mass_total, mass_newer, freed_old = 0.0, 0.0, int((freed & (owner < t)).sum())
    for g in groups:
        S = (freed & g["members"]).nonzero().squeeze(1)
        if len(S) == 0:
            continue
        mu, C = g["mu"], g["C"]
        K = (keep & g["elig"]).nonzero().squeeze(1) if rung == "multi" else keep.new_zeros(0).long()
        if len(K):
            CKK = C[K][:, K]
            ridge = RIDGE * CKK.diagonal().mean()
            As = torch.linalg.solve(CKK + ridge * torch.eye(len(K), dtype=C.dtype, device=dev), C[K][:, S]).T
            shift = mu[S] - As @ mu[K]
            newer = owner[K] > min(g["tasks"])
        else:
            shift = mu[S] if rung != "prune" else torch.zeros_like(mu[S])
        for Wo, bo in outs:
            WS = Wo[:, S].double()
            if len(K):
                fo = WS @ As
                Wo[:, K] += fo.to(Wo.dtype)
                mass_total += fo.pow(2).sum().item()
                mass_newer += fo[:, newer].pow(2).sum().item()
            bo += (WS @ shift).to(bo.dtype)
    for Wo, _ in outs:
        Wo[:, freed] = 0
    owner[freed] = -1
    return freed_old, mass_newer / max(mass_total, 1e-30)


@torch.no_grad()
def plan_layer(net, l, t, owners, src):
    """Build the selection problem of layer l: (outs, groups, Wb, C, elig, members)."""
    outs = out_columns(net, l, t)
    W = torch.cat([Wo.double() for Wo, _ in outs], 0)
    groups = layer_groups(net, l, t, owners, src)
    members = torch.stack([g["members"] for g in groups])
    Wb = W[None] * members[:, None, :]
    C = torch.stack([g["C"] for g in groups])
    elig = torch.stack([g["elig"] for g in groups])
    return outs, groups, Wb, C, elig, members


@torch.no_grad()
def free_layer(net, l, t, owners, src, tau, rung="multi", budget="layer", gamma=1.0, cur_only=False):
    """Free the redundant neurons of hidden layer l under the budget.

    rung      multi (least-squares fold onto all kept neurons), bias (replace by the mean), prune (replace by 0)
    budget    layer | group (lifetime, see selection.py)
    cur_only  M-cur ablation: neurons of older tasks are never freed
    Returns (rel. predicted error left, #old freed, newer fold mass)."""
    owner = owners[l]
    used = owner >= 0
    outs, groups, Wb, C, elig, members = plan_layer(net, l, t, owners, src)
    mode = "group" if budget == "group" else "layer"
    allow = group_allow(groups, t, tau, gamma) if mode == "group" else tau
    if rung == "multi":
        sel = Selector(Wb, C, elig)
        E = sel.E
        del Wb
        if cur_only:
            for j in (used & (owner < t)).nonzero().squeeze(1).tolist():
                sel.take(j)
        forward_select(sel, mode, allow)
        keep = sel.keep.clone()
        cost = sel.cost.sum().item()
        del sel
    else:
        X = C.clone()
        if rung == "prune":                                            # uncentred: replacing by 0 also loses the mean
            mus = torch.stack([g["mu"] for g in groups])
            X = X + mus[:, :, None] * mus[:, None, :] * (elig[:, :, None] & elig[:, None, :])
        E = (((Wb @ C) * Wb).sum((1, 2)))
        keep, costs = drop_select(Wb, X, members, E, mode, allow, used)
        cost = costs.sum().item()
    fo, fn = fold(outs, owner, groups, keep, rung, t)
    return max(cost, 0.0) / max(E.sum().item(), 1e-30), fo, fn
