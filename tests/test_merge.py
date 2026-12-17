"""Correctness tests for the merge code (src/method).

  merge cost     the empirical E||dz||^2 of a fold equals tr(W C_{|K} W^T) on the same data (Prop. 2)
  greedy gain    the gain ||W c||^2 / c_jj equals the actual cost decrease at every step (Prop. 3), per group
  drop rungs     the prune / bias-fold cost tracked by drop_select equals tr(W_S X_SS W_S^T)
  protection     old-task outputs are bit-identical after training a new task
  invariant      after every merge: used neurons never read free ones, and owner(r) <= owner(k)

Statistics are float64; the least-squares fold uses the ridge method.fold.RIDGE (1e-9 x mean diagonal of C_KK).
Run: .venv/bin/python -m pytest tests -q
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.nets import SeqNet  # noqa: E402
from core.training import train_projected  # noqa: E402
from method.fold import free_layer  # noqa: E402
from method.ownership import out_columns, train_free  # noqa: E402
from method.selection import Selector, drop_select  # noqa: E402
from method.stats import N_REC, StatSource, forward_to  # noqa: E402

DIMS = [12, 24, 16, 10]


def make_tasks(n_tasks=3, n=1500, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    tasks = []
    for t in range(n_tasks):
        X = torch.randn(n, DIMS[0], generator=g, dtype=dtype)
        Wt = torch.randn(DIMS[0], 3, generator=g, dtype=dtype)
        y = (X @ Wt).argmax(1)
        tasks.append({"train": (X, y), "test": (X[:500].clone(), y[:500].clone()), "classes": 3})
    return tasks


def fresh_state(tasks, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    net = SeqNet([tk["classes"] for tk in tasks], DIMS).to(dtype)
    owner = [torch.zeros(d, dtype=torch.long) for d in DIMS[1:]]
    return net, owner


def readers(net, l, t):
    outs = out_columns(net, l, t)
    return torch.cat([W.double() for W, _ in outs], 0), torch.cat([b.double() for _, b in outs], 0)


def schur_cost(W, C, K):
    """tr(W C_{|K} W^T) computed directly (no pivoting)."""
    if len(K) == 0:
        return ((W @ C) * W).sum().item()
    CK = C[:, K]
    Cc = C - CK @ torch.linalg.solve(C[K][:, K], CK.T)
    return ((W @ Cc) * W).sum().item()


# ------------------------------------------------------------------------------------------------ merge cost


@pytest.mark.parametrize("l", [0, 1, 2])
@pytest.mark.parametrize("tau", [3e-2, 0.1, 0.3])
def test_merge_cost_matches_empirical(l, tau):
    tasks = make_tasks(1)
    net, owner = fresh_state(tasks)
    src = StatSource("stored", tasks)
    src.record(net, 0)
    X = tasks[0]["train"][0][:N_REC]
    H = forward_to(net, X, l + 1)
    W0, b0 = readers(net, l, 0)
    mu = H.mean(0)
    C = (H - mu).T @ (H - mu) / H.shape[0]
    E_tot = ((W0 @ C) * W0).sum().item()
    rel, _, _ = free_layer(net, l, 0, owner, src, tau)
    W1, b1 = readers(net, l, 0)
    dz = H @ (W1 - W0).T + (b1 - b0)
    emp = dz.pow(2).sum(1).mean().item()
    K = (owner[l] >= 0).nonzero().squeeze(1)
    direct = schur_cost(W0, C, K)
    assert int((owner[l] < 0).sum()) > 0, "nothing was freed; the test needs a looser tau"
    assert emp == pytest.approx(direct, rel=1e-5, abs=1e-12 * E_tot)          # Prop. 2 on the same data
    assert rel * E_tot == pytest.approx(direct, rel=1e-5, abs=1e-12 * E_tot)  # the tracked (predicted) cost
    assert rel <= tau * (1 + 1e-9)
    assert (W1[:, owner[l] < 0] == 0).all()


# ------------------------------------------------------------------------------------------------ greedy gain


def random_problem(n=30, m=7, G=3, rank=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = []
    for _ in range(G):
        B = torch.randn(n, rank, generator=g, dtype=torch.float64)
        C.append(B @ B.T + 1e-3 * torch.eye(n, dtype=torch.float64))
    C = torch.stack(C)
    W = torch.randn(m, n, generator=g, dtype=torch.float64)
    gid = torch.randint(0, G, (n,), generator=g)
    members = torch.stack([gid == k for k in range(G)])
    elig = torch.stack([gid <= k for k in range(G)])                  # oneway: group k may use owners <= k
    Wb = W[None] * members[:, None, :]
    return Wb, C, elig, members


def test_greedy_gain_equals_cost_decrease():
    Wb, C, elig, _ = random_problem()
    sel = Selector(Wb, C, elig)
    for _ in range(20):
        K = sel.keep.nonzero().squeeze(1)
        before = [schur_cost(Wb[k], C[k], K[elig[k, K]]) for k in range(len(C))]
        assert torch.allclose(sel.cost, torch.tensor(before, dtype=torch.float64), rtol=1e-8)
        gains = sel.gains()
        j = int(gains.sum(0).argmax())
        sel.take(j)
        K2 = sel.keep.nonzero().squeeze(1)
        after = [schur_cost(Wb[k], C[k], K2[elig[k, K2]]) for k in range(len(C))]
        for k in range(len(C)):
            assert gains[k, j].item() == pytest.approx(before[k] - after[k], rel=1e-7, abs=1e-9 * before[k])
        assert torch.allclose(sel.cost, torch.tensor(after, dtype=torch.float64), rtol=1e-7, atol=1e-10)


def test_greedy_is_best_single_step():
    """Every step picks the candidate with the largest total cost decrease (checked exhaustively)."""
    Wb, C, elig, _ = random_problem(seed=1)
    sel = Selector(Wb, C, elig)
    for _ in range(8):
        K = sel.keep.nonzero().squeeze(1)
        base = sum(schur_cost(Wb[k], C[k], K[elig[k, K]]) for k in range(len(C)))
        dec = []
        for j in range(C.shape[-1]):
            if sel.keep[j]:
                dec.append(-1.0)
                continue
            K2 = torch.cat([K, torch.tensor([j])])
            dec.append(base - sum(schur_cost(Wb[k], C[k], K2[elig[k, K2]]) for k in range(len(C))))
        j = int(sel.gains().sum(0).argmax())
        assert dec[j] == pytest.approx(max(dec), rel=1e-7)
        sel.take(j)


@pytest.mark.parametrize("rung", ["prune", "bias"])
def test_drop_select_cost_exact(rung):
    Wb, C, elig, members = random_problem(seed=2)
    mu = torch.randn(C.shape[0], C.shape[1], dtype=torch.float64)
    X = C + mu[:, :, None] * mu[:, None, :] if rung == "prune" else C
    E = ((Wb @ C) * Wb).sum((1, 2))
    used = torch.ones(C.shape[1], dtype=torch.bool)
    keep, cost = drop_select(Wb, X, members, E, "layer", 0.3, used)
    S = (~keep).nonzero().squeeze(1)
    assert len(S) > 0
    for k in range(len(C)):
        WS = Wb[k][:, S]
        assert cost[k].item() == pytest.approx(((WS @ X[k][S][:, S]) * WS).sum().item(), rel=1e-9, abs=1e-12)
    assert cost.sum().item() <= 0.3 * E.sum().item() * (1 + 1e-12)


# ------------------------------------------------------------------------------------------------ protection + invariant


def check_invariant(net, owner, t):
    for l in range(2):
        W = net.layers[l + 1].weight
        rows = owner[l + 1] >= 0
        nz = (W[rows] != 0)
        assert not (nz & (owner[l] < 0)[None, :]).any(), f"a used neuron of layer {l + 2} reads a free one"
        ok = owner[l][None, :] <= owner[l + 1][rows][:, None]
        assert not (nz & ~ok).any(), f"owner order violated between layers {l + 1} and {l + 2}"
    for s in range(t + 1):
        nz = (net.heads[s].weight != 0).any(0)
        assert not (nz & (owner[2] < 0)).any(), f"head {s} reads a free neuron"
        assert not (nz & (owner[2] > s)).any(), f"head {s} reads a newer neuron"


@pytest.mark.parametrize("stats", ["stored", "oracle"])
@pytest.mark.parametrize("rung", ["multi", "bias", "prune"])
def test_exact_protection_and_invariant(stats, rung):
    tasks = make_tasks(4, dtype=torch.float32)
    net, owner = fresh_state(tasks, dtype=torch.float32)
    src = StatSource(stats, tasks)
    for t, task in enumerate(tasks):
        if t == 0:
            train_projected(net, [*net.layers.parameters(), *net.heads[0].parameters()], task["train"], 0, 2, 0, [], [])
        else:
            frozen = {s: net(tasks[s]["test"][0], s).clone() for s in range(t)}
            train_free(net, owner, task, t, 2, t)
            for s in range(t):                                         # bit-identical, not just close
                assert torch.equal(net(tasks[s]["test"][0], s), frozen[s]), f"task {s} changed while training {t}"
            check_invariant(net, owner, t)
        src.record(net, t)
        src.invalidate()
        for l in range(3):
            free_layer(net, l, t, owner, src, 3e-2, rung)
            src.invalidate(from_k=l + 2)
        check_invariant(net, owner, t)
        assert all(int((o < 0).sum()) > 0 for o in owner), "nothing freed; loosen tau"
