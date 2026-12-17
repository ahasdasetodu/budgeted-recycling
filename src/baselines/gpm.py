"""GPM-style dense null-space projection (Saha et al. 2021; Adam-NSCL style projection of the accumulated change).

After each task t, Sigma_t (second moment of the input of every trunk layer on task-t data) is added to Sigma_old.
For the next task, the k top eigen-directions of Sigma_old holding a fraction `energy` of its trace are protected:
the change of every trunk weight row stays orthogonal to them. Task 0 trains the whole trunk (with biases); later
tasks train trunk weights (biases frozen) + the new head.
leak = fraction of tr Sigma_old left in the free subspace, per layer (the expected interference of an isotropic update).
"""

from dataclasses import dataclass

import numpy as np
import torch

from core.learner import Learner
from core.training import input_sigmas, train_projected


@dataclass
class GPMConfig:
    energy: float = 0.97


def dense_proj(P):
    """Projector given as a dense n x n matrix acting on the input side."""
    return lambda D: D @ P


def null_space_projectors(sig_old, energy, device):
    projs, ks, leaks = [], [], []
    for S in sig_old:
        n = S.shape[0]
        lam, V = torch.linalg.eigh(S.double())
        lam, V = lam.flip(0).clamp_min(0), V.flip(1).float()
        k = min(int(((lam.cumsum(0) / lam.sum()) < energy).sum()) + 1, n)
        ks.append(k)
        Vk = V[:, :k]
        projs.append(dense_proj((torch.eye(n) - Vk @ Vk.T).to(device)))
        leaks.append(1.0 - (lam[:k].sum() / lam.sum()).item())
    return projs, ks, leaks


class GPMLearner(Learner):
    def __init__(self, run, tasks, device, cfg: GPMConfig):
        super().__init__(run, tasks, device)
        self.cfg = cfg
        self.sig_old, self.leaks = None, []

    def config(self):
        return {"variant": "dense", "energy": self.cfg.energy}

    def train_task(self, t, task):
        net = self.net
        head = list(net.heads[t].parameters())
        log = {}
        if t == 0:
            params, projs = [*net.layers.parameters(), *head], []
        else:
            params = [l.weight for l in net.layers] + head
            projs, ks, leaks = null_space_projectors(self.sig_old, self.cfg.energy, self.device)
            self.leaks.append(leaks)
            log = {"protected_k_per_task": "/".join(map(str, ks)),
                   "leak_per_task": "/".join(f"{x:.4f}" for x in leaks)}
        W0 = [l.weight.detach().clone() for l in net.layers]
        train_projected(net, params, task["train"], t, self.run.epochs, self.run.seed * 100 + t, W0 if projs else [],
                        projs)
        return log

    def finalize_task(self, t, task, probe):
        sig_t = input_sigmas(self.net, task["train"][0])
        self.sig_old = sig_t if self.sig_old is None else [a + b for a, b in zip(self.sig_old, sig_t)]
        return {}

    def summary(self):
        return {"leak_mean": float(np.mean(self.leaks)) if self.leaks else ""}
