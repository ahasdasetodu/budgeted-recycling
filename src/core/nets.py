"""The network: a shared ReLU trunk (fc1-fc3, 784-1024-512-256 at full width) with one linear head per task."""

import torch.nn as nn
import torch.nn.functional as F

DIMS = [784, 1024, 512, 256]


def scaled_dims(width=1.0):
    """Trunk sizes with the hidden widths multiplied by `width` (the input size stays 784)."""
    return [DIMS[0]] + [max(1, int(round(d * width))) for d in DIMS[1:]]


class SeqNet(nn.Module):
    """Task-sequence network: heads indexed 0..T-1, head t with classes_per_task[t] outputs."""

    def __init__(self, classes_per_task, dims=None):
        super().__init__()
        dims = dims or DIMS
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(3)])
        self.heads = nn.ModuleList([nn.Linear(dims[-1], c) for c in classes_per_task])

    def features(self, x, capture=None):
        h = x.flatten(1)
        for layer in self.layers:
            if capture is not None:
                capture.append(h)
            h = F.relu(layer(h))
        return h

    def forward(self, x, task):
        return self.heads[task](self.features(x))
