"""Training loop (Adam, lr 1e-3, batch 256, cross-entropy) with optional projection, accuracy, input second moments."""

import torch
import torch.nn.functional as F


def train_projected(net, params, data, task, epochs, seed, W0, projectors, lr=1e-3, bs=256):
    """Train `params` on task `task`; after every step each trunk weight is reset to W0 + proj(W - W0).

    Projecting the accumulated change, not the gradient, because Adam's per-coordinate scaling would otherwise
    leak out of the subspace. W0 = projectors = [] trains without constraints (proj None = that layer unconstrained).
    """
    X, y = data
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g).to(y.device)
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(net(X[idx], task), y[idx]).backward()
            opt.step()
            with torch.no_grad():
                for layer, W, proj in zip(net.layers, W0, projectors):
                    if proj is not None:
                        layer.weight.copy_(W + proj(layer.weight - W))


@torch.no_grad()
def acc(net, data, task):
    net.eval()
    X, y = data
    correct = sum((net(X[i:i + 4096], task).argmax(1) == y[i:i + 4096]).sum().item() for i in range(0, len(y), 4096))
    return correct / len(y)


@torch.no_grad()
def input_sigmas(net, X, n=2048):
    """Sigma = E[a a^T] of the input a of every trunk layer, on the first n samples of X (CPU, float32)."""
    cap = []
    net.features(X[:n], capture=cap)
    return [(h.T.double() @ h.double() / h.shape[0]).float().cpu() for h in cap]
