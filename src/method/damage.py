"""Predicted vs measured damage of a merge (the --diag rows): the method's closed-form prediction from its stored
statistics, against the change measured on held-out inputs (via the protocol's Probe, for measurement only)."""

import torch

from method.ownership import out_columns
from method.stats import forward_to


def rel_change(Z1, Z0):
    """E||Z1 - Z0||^2 / E||Z0 - E Z0||^2 (rows = inputs)."""
    return (Z1 - Z0).pow(2).sum(1).mean().item() / max((Z0 - Z0.mean(0)).pow(2).sum(1).mean().item(), 1e-30)


def head_rows(net, t):
    offs, o = [], 0
    for s in range(t + 1):
        k = net.heads[s].out_features
        offs.append((o, o + k))
        o += k
    return offs


@torch.no_grad()
def out_snapshot(net, l, t):
    """The readers of layer l stacked, (W, b) in double: taken before a fold, compared by layer_damage after it."""
    outs = out_columns(net, l, t)
    return (torch.cat([Wo.double() for Wo, _ in outs], 0).clone(), torch.cat([bo.double() for _, bo in outs], 0).clone())


@torch.no_grad()
def layer_damage(net, l, t, R_next, before, src, probe):
    """Per old task u <= t: predicted (method's statistics) and measured (held-out, current activations) relative
    change of the input to the readers of layer l that task u depends on, caused by this layer's fold alone."""
    outs = out_columns(net, l, t)
    Wa = torch.cat([Wo.double() for Wo, _ in outs], 0)
    ba = torch.cat([bo.double() for _, bo in outs], 0)
    Wb_, bb_ = before
    dW, db = Wa - Wb_, ba - bb_
    hr = head_rows(net, t) if l == 2 else None
    out = {}
    for u in range(t + 1):
        rows = R_next[:, u] if l < 2 else torch.zeros(len(ba), dtype=torch.bool, device=ba.device)
        if l == 2:
            rows[hr[u][0]:hr[u][1]] = True
        if not rows.any():
            continue
        N, S1, S2 = src.get(net, u, l + 1)
        mu = S1 / N
        G2 = S2 / N
        C = G2 - torch.outer(mu, mu)
        D, d = dW[rows], db[rows]
        pred_num = ((D @ G2) * D).sum() + 2 * (D @ mu) @ d + d @ d
        W0 = Wb_[rows]
        pred_den = ((W0 @ C) * W0).sum()
        H = forward_to(net, probe.inputs(u), l + 1)
        dz = H @ D.T + d
        z0 = H @ W0.T
        meas = dz.pow(2).sum(1).mean() / (z0 - z0.mean(0)).pow(2).sum(1).mean().clamp_min(1e-30)
        out[u] = (pred_num.item() / max(pred_den.item(), 1e-30), meas.item())
    return out
