"""The recycling framework shared by the merge method and the pruning baselines (CLNP, Eidetic).

Every hidden neuron has an owner (the task it was trained for) or is free (owner -1). Task t trains only the free
neurons (fresh incoming weights, reading old and free neurons) plus its head; old neurons and old heads are frozen.
Freed neurons have their outgoing columns zeroed, so old neurons never read free ones: training task t cannot change
the outputs of older tasks at all.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def new_owners(net, value=0):
    """Owner vector of every hidden layer, all set to `value` (0 = trained by task 0, -1 = free)."""
    return [torch.full((l.out_features,), value, dtype=torch.long, device=l.weight.device) for l in net.layers]


def counts(mask_per_layer):
    return "/".join(str(int(m.sum())) for m in mask_per_layer)


def out_columns(net, l, t):
    """(weight, bias) pairs that read hidden layer l: the next layer, or every head trained so far."""
    if l < 2:
        return [(net.layers[l + 1].weight, net.layers[l + 1].bias)]
    return [(net.heads[s].weight, net.heads[s].bias) for s in range(t + 1)]


@torch.no_grad()
def reader_sets(net, owner, t):
    """R[l][j, u]: task u's output depends on hidden neuron j of layer l (u <= t)."""
    R = [None] * 3
    R[2] = torch.stack([(net.heads[u].weight != 0).any(0) for u in range(t + 1)], 1)
    for l in (1, 0):
        R[l] = ((net.layers[l + 1].weight != 0).double().T @ R[l + 1].double()) > 0
    return [r & (o >= 0)[:, None] for r, o in zip(R, owner)]


def groups_of(Rl, owner):
    """Neurons of one layer grouped by reader set: [(members mask, tasks that read them)], oldest first."""
    used = owner >= 0
    keys = torch.unique(Rl[used], dim=0)
    out = []
    for key in keys:
        members = used & (Rl == key).all(1)
        tasks_u = key.nonzero().squeeze(1).tolist()
        if tasks_u:
            out.append((members, tasks_u))
    return sorted(out, key=lambda g: (g[1][0], len(g[1])))


def train_free(net, owner, task, t, epochs, seed, lr=1e-3, bs=256, l1=0.0, l1w=0.0):
    """Train the free neurons (fresh incoming weights) and head t; old neurons frozen. The free neurons become task t's.

    l1 > 0 adds an activation penalty l1 * sum_l mean_batch sum_{j being trained} |h_j|; l1w > 0 adds CLNP's L1 weight
    penalty l1w * sum_l ||rows being trained of W_l||_1 (Golkar et al. 2019 penalise weights, not activations)."""
    dev = owner[0].device
    free = [o < 0 for o in owner]
    W0, masks = [], []
    with torch.no_grad():
        for l, layer in enumerate(net.layers):
            rows = free[l]
            if l > 0:
                assert layer.weight[~rows][:, free[l - 1]].abs().sum() == 0, "freed -> old must be 0"
            fresh = nn.Linear(layer.in_features, layer.out_features).to(dev)
            layer.weight[rows] = fresh.weight[rows]
            layer.bias[rows] = fresh.bias[rows]
            Wa0 = torch.cat([layer.weight, layer.bias[:, None]], 1).detach().clone()
            W0.append(Wa0)
            masks.append(rows[:, None].expand_as(Wa0).clone())     # trainable entries: free rows only
        for s in range(t):
            assert net.heads[s].weight[:, free[2]].abs().sum() == 0, "old heads must not read freed neurons"
        for l in range(3):
            owner[l][free[l]] = t
    opt = torch.optim.Adam([*net.layers.parameters(), *net.heads[t].parameters()], lr=lr)
    X, y = task["train"]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g).to(y.device)
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            if l1 > 0:
                h, pen = X[idx], 0.0
                for l, layer in enumerate(net.layers):
                    h = F.relu(layer(h))
                    pen = pen + h[:, free[l]].sum(1).mean()
                loss = F.cross_entropy(net.heads[t](h), y[idx]) + l1 * pen
            else:
                loss = F.cross_entropy(net(X[idx], t), y[idx])
            if l1w > 0:
                loss = loss + l1w * sum(layer.weight[free[l]].abs().sum() for l, layer in enumerate(net.layers))
            loss.backward()
            opt.step()
            with torch.no_grad():
                for layer, Wa0, m in zip(net.layers, W0, masks):
                    layer.weight.copy_(torch.where(m[:, :-1], layer.weight, Wa0[:, :-1]))
                    layer.bias.copy_(torch.where(m[:, -1], layer.bias, Wa0[:, -1]))
