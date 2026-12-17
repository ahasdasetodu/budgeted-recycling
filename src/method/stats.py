"""Activation statistics: per task and level, the moments (N, sum h, sum h h^T), recorded once and summed over tasks.

Level k = the input of trunk layer k (0 = the image x, 1..3 = after hidden layer k). Sums of several tasks are just
added, so no data is needed to combine them.
"""

import torch
import torch.nn.functional as F

N_REC = 4096   # training inputs per task used for the recorded statistics


def moments(H):
    return (H.shape[0], H.sum(0), H.T @ H)


@torch.no_grad()
def forward_to(net, X, k):
    """Activations of stats level k (0 = input x, 1..3 = hidden layers), in double."""
    h = X
    for layer in net.layers[:k]:
        h = F.relu(layer(h))
    return h.double()


class StatSource:
    """Moments of every stats level on every task recorded so far.

    stored  the moments recorded at the end of each task, never refreshed (data-free: no old inputs are kept).
    oracle  recomputed with the current network on the same recorded inputs (used where the task's data is still
            available, e.g. right after training it).
    """

    def __init__(self, mode, tasks, n_rec=N_REC):
        assert mode in ("stored", "oracle"), mode
        self.mode, self.tasks, self.n_rec = mode, tasks, n_rec
        self.rec, self.cache = [], {}

    def _inputs(self, u):
        return self.tasks[u]["train"][0][:self.n_rec]

    @torch.no_grad()
    def record(self, net, u):
        X = self._inputs(u)
        self.rec.append([moments(forward_to(net, X, k)) for k in range(4)])

    @torch.no_grad()
    def refresh(self, net, u, from_k):
        """Re-record task u's moments of levels >= from_k with the current network (its inputs are still available
        while task u is the current task): stepwise statistics after a lower layer has been merged."""
        X = self._inputs(u)
        for k in range(from_k, 4):
            self.rec[u][k] = moments(forward_to(net, X, k))

    def invalidate(self, from_k=0):
        self.cache = {key: v for key, v in self.cache.items() if key[1] < from_k}

    @torch.no_grad()
    def get(self, net, u, k):
        if k == 0 or self.mode == "stored":
            return self.rec[u][k]
        if (u, k) not in self.cache:
            self.cache[(u, k)] = moments(forward_to(net, self._inputs(u), k))
        return self.cache[(u, k)]

    def mixture(self, net, tasks_u, k):
        N, S1, S2 = 0, 0, 0
        for u in tasks_u:
            n, s1, s2 = self.get(net, u, k)
            N, S1, S2 = N + n, S1 + s1, S2 + s2
        return N, S1, S2
