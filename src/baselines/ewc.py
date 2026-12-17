"""Online EWC (Kirkpatrick et al. 2017; one cumulative diagonal Fisher, latest anchor) with per-task heads: all trunk
parameters + the new head train on task t with CE + lam/2 * sum F (theta - theta*)^2; old heads frozen."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from core.learner import Learner


@dataclass
class EWCConfig:
    lam: float = 100.0


def fisher_diag(net, X, task, n=512):
    """Diagonal Fisher of the trunk parameters on task-t inputs, labels sampled from the model (per-sample grads)."""
    net.eval()
    params = list(net.layers.parameters())
    fis = [torch.zeros_like(q) for q in params]
    g = torch.Generator(device="cpu").manual_seed(0)
    for i in range(min(n, len(X))):
        logits = net(X[i:i + 1], task)
        y = torch.multinomial(F.softmax(logits.detach(), 1).cpu(), 1, generator=g).squeeze(1).to(X.device)
        grads = torch.autograd.grad(F.cross_entropy(logits, y), params)
        for f_, gr in zip(fis, grads):
            f_ += gr.pow(2)
    return [f_ / min(n, len(X)) for f_ in fis]


def train_ewc(net, params, data, task, epochs, seed, anchor, fisher, lam, lr=1e-3, bs=256):
    X, y = data
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    trunk = list(net.layers.parameters())
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g).to(y.device)
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = F.cross_entropy(net(X[idx], task), y[idx])
            if fisher is not None:
                loss = loss + lam / 2 * sum((f_ * (q - a).pow(2)).sum() for f_, q, a in zip(fisher, trunk, anchor))
            loss.backward()
            opt.step()


class EWCLearner(Learner):
    def __init__(self, run, tasks, device, cfg: EWCConfig):
        super().__init__(run, tasks, device)
        self.cfg = cfg
        self.fisher, self.anchor = None, None

    def config(self):
        return {"variant": "ewc", "energy": self.cfg.lam}     # 'energy' column: the swept parameter, as for GPM

    def train_task(self, t, task):
        net = self.net
        params = [*net.layers.parameters(), *net.heads[t].parameters()]
        train_ewc(net, params, task["train"], t, self.run.epochs, self.run.seed * 100 + t, self.anchor, self.fisher,
                  self.cfg.lam)
        return {}

    def finalize_task(self, t, task, probe):
        f_t = fisher_diag(self.net, task["train"][0], t)
        self.fisher = f_t if self.fisher is None else [a + b for a, b in zip(self.fisher, f_t)]
        self.anchor = [q.detach().clone() for q in self.net.layers.parameters()]
        return {}
