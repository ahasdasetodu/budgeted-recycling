"""Toy illustration for docs/cl_idea.tex: three ways to replace a neuron that is about to be freed.

A neuron h_4 whose activity is (almost) a combination of two other neurons, 0.7 h_1 + 0.3 h_2, over 60 inputs.
Pruning replaces it by 0, the bias fold by its average, merging by the best combination of the neurons that stay.
"""

import matplotlib.pyplot as plt
import numpy as np


def toy(out):
    rng = np.random.default_rng(3)
    n = 60
    t = np.linspace(0, 6, n)
    h1 = np.maximum(0, np.sin(t) + 0.4 * rng.standard_normal(n) + 0.3)
    h2 = np.maximum(0, np.cos(1.3 * t) + 0.4 * rng.standard_normal(n) + 0.5)
    h4 = 0.7 * h1 + 0.3 * h2 + 0.06 * rng.standard_normal(n)
    X = np.stack([h1, h2, np.ones(n)], 1)
    coef = np.linalg.lstsq(X, h4, rcond=None)[0]
    fit = X @ coef

    with plt.style.context("default"):            # its own look, independent of the results figures' style
        plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(6.2, 2.3))
        ax.plot(h4, color="#222222", lw=2.4, label="$h_4$ (the neuron to free)")
        ax.plot(np.zeros(n), color="#e5484d", lw=2, label="prune: replace by 0")
        ax.plot(np.full(n, h4.mean()), color="#f2a600", lw=2, label="bias fold: replace by its average")
        ax.plot(fit, color="#257de0", lw=2, ls="--",
                label=f"merge: {coef[0]:.2f}$\\,h_1$ + {coef[1]:.2f}$\\,h_2$ + {coef[2]:.2f}")
        ax.set(xlabel="input examples of task 1", ylabel="activation", yticks=[])
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
