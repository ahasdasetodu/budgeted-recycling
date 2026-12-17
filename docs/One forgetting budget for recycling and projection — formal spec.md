# One forgetting budget for recycling and projection — formal spec

Nov 30, 2026 · @Krzysiek

## Goal

Each old task gets one forgetting budget, fixed when the task ends, and the method spends it on two moves: re-routing redundant neurons to free them (the current method) and letting old neurons keep learning in directions old tasks barely use (the free-directions idea). Both moves change the same quantity, the next layer's pre-activations on old tasks' data. So their damage is one closed-form number, computed from the statistics already stored.

**Claim to test:** under a per-task lifetime budget, splitting it between the two moves beats spending it all on either one, and the gain is largest in narrow networks.

A split parameter ρ in \[0, 1\] covers both ends. ρ = 1 is the current merge-only method; ρ = 0 is a GPM-like projection method with an exact per-task damage budget.

## Setup and notation

The setting is the one in the concept note: an MLP with hidden layers l = 1, …, L, one head per task, and task identity known at test time. Append a constant 1 to every layer's input, so the bias is just the last column of W.

```latex
\bar h = \begin{bmatrix} h \\ 1 \end{bmatrix},\qquad z^{l} = W^{l}\,\bar h^{\,l-1},\qquad h^{l} = \mathrm{ReLU}(z^{l}),\qquad h^{0} = x
```

- **Owners.** Every hidden neuron i has an owner o(i), the task it was trained for. Freed neurons get the new task as owner.
- **Read rule.** W^l\[i, j\] may be nonzero only if o(j) ≤ o(i). Head r reads only neurons with owner ≤ r.
- **Rows that matter for task r.** R\_r^l = the neurons of layer l with owner ≤ r, plus head r when l is the head layer. Task r's output depends only on these rows, so damage to task r is measured on them alone.
- **Stored statistics.** For each task r and each layer input (l = 0, …, L−1), store the augmented uncentred second moment below. It comes from the three sums you already keep (count, sum, sum of products), so it needs no new data. The last column is the mean, and the owner-group moments of the note are sums of these.

```latex
M^{l}_{r} = \mathbb{E}_{x \sim \text{task } r}\big[\,\bar h^{\,l}\,\bar h^{\,l\top}\big]
```

- **Signal.** σ\_r^l = tr(W\_{R\_r} M\_r W\_{R\_r}ᵀ), measured once when task r ends. Every damage is reported relative to it, as in the note.

When the layer is clear from context, the superscript l is dropped below.

## One damage formula for both moves

Any change to layer l's weights is a matrix D added to W, acting on the same input h̄. On task r's data, the rows that matter change by D\_{R\_r} h̄, so the damage is exact and needs only M\_r:

```latex
\delta_r(D) \;=\; \mathbb{E}_r\big\|D_{R_r}\,\bar h\big\|^2 \;=\; \operatorname{tr}\!\big(D_{R_r}\,M_r\,D_{R_r}^{\top}\big)
```

**Merge as a D.** Free set S, kept set K in the layer below, fit h\_S ≈ A h\_K + d by least squares, then re-route as now: W\_{:K} += W\_{:S}A, b += W\_{:S}d, W\_{:S} ← 0. The pre-activations change by minus W\_{:S} times the fit residual, so D\_merge is that residual map:

```latex
D_{m} = -\,W_{:S}\,B,\qquad B\,\bar h = h_S - A\,h_K - d
```

Then δ\_r(D\_m) is exactly the merge damage of the note, evaluated on task r's moments.

**Projection as a D.** ΔW is the change to old rows (neurons with owner < t) while task t trains. Row i may only use columns with owner ≤ o(i), plus the bias column. Freed columns S now belong to task t, so the read rule already excludes them. D\_proj = ΔW.

**Both in one round.** The damage of the sum is exact, cross term included:

```latex
\delta_r(D_m + \Delta W) \;=\; \delta_r(D_m) \;+\; 2\operatorname{tr}\!\big(D_{m,R_r}\,M_r\,\Delta W_{R_r}^{\top}\big) \;+\; \delta_r(\Delta W)
```

The cross term is exactly zero when the fit was done on M\_r itself, because the least-squares residual is orthogonal to the kept neurons and the constant. With owner-group fits it is small but not zero, so compute it rather than drop it.

## Per-task lifetime budget in RMS units

Keep the budget in square-root (RMS) units, because those add across rounds and squared damages do not. For two rounds, E‖(D₁+D₂)h̄‖² can exceed δ(D₁) + δ(D₂) when the changes line up. So the note's lifetime bound ("at most 3τ/(1−γ)") is not strictly a bound on the cumulative change. The triangle inequality for the RMS norm is:

```latex
\sqrt{\delta_r\big(\textstyle\sum_k D_k\big)} \;\le\; \sum_k \sqrt{\delta_r(D_k)}
```

**Allowance.** Task r gets this allowance in layer l at round t > r, with a cap fixed the moment task r ends:

```latex
a^{l}_{r}(t) = \sqrt{\tau\,\sigma^{l}_{r}}\;\gamma^{\,t-r-1},\qquad \sum_{t>r} a^{l}_{r}(t) \;\le\; \frac{\sqrt{\tau\,\sigma^{l}_{r}}}{1-\gamma}
```

In relative terms, task r's cumulative RMS change in any layer stays below √τ/(1−γ). Keep a running total spent\_r^l, and add √δ\_r of each round's combined D to it.

**Split between the two moves.** Merging comes first in a round and may use a share ρ of the allowance. Projection is then bounded by the exact combined damage, so any allowance merging left unused passes to projection automatically:

```latex
\sqrt{\delta_r(D_m)} \;\le\; \rho\,a_r(t),\qquad \sqrt{\delta_r(D_m + \Delta W)} \;\le\; a_r(t)\qquad \text{for every old task } r
```

**Optional exact tracking.** For the experiments, also keep each task's cumulative D (one weight-sized matrix per task and layer). Its damage is exact rather than a triangle-inequality bound, which shows how loose the RMS sum is.

## Algorithm: one round

This is the note's loop with one change: old rows keep training in step 3, under the same budget as the merge. Round t runs after task t−1 is trained and covers training task t.

1. **Record.** Run N training inputs of task t−1 through the network, then accumulate M\_{t−1}^l for every layer input, including x if layer-1 rows are projected. Store σ\_{t−1}^l, set spent\_{t−1}^l = 0, then discard the inputs.
2. **Merge, bottom layer to top.** Use the same greedy selection as now, but with a stopping test per old task: stop once √δ\_r(D\_m) ≤ ρ·a\_r(t) holds for every old r in the layer above. Re-measure the current task's statistics layer by layer, as now. Freed neurons get owner t and fresh weights.
3. **Train task t** for E epochs. Three kinds of parameter train:
   - freed neurons' incoming weights, with no constraint;
   - task t's head, with no constraint;
   - old rows (owner < t), as a change ΔW from the start of the round, with masked and projected gradients.

   Masking: row i only updates columns with owner ≤ o(i), plus bias. Projection: for rows owned by s, project the gradient away from the top-energy directions of the pooled moment Σ\_{r=s}^{t−1} M\_r. That pooled moment is the owner running sum you already keep, and the projection works exactly like GPM with energy threshold ε. The projection is a preconditioner that stops the budget being wasted; the guarantee comes from step 4.
4. **Check the budget.** Every k steps and at the end, compute δ\_r(D\_m + ΔW) for every old r in every layer. If any exceeds a\_r(t)², shrink ΔW with the closed-form rescale in the next section.
5. **Book it.** Add √δ\_r(D\_m + ΔW) to spent\_r^l for every old r. Old heads stay frozen throughout.

At ρ = 0 no neurons are freed, so task t trains only its head and the projected old rows. That is the GPM-with-budget end of the sweep.

## Enforcing the budget: closed-form rescale

Scaling ΔW by c makes the combined damage a quadratic in c. So the largest c that keeps every old task within its allowance has a closed form:

```latex
m_r = \delta_r(D_m),\quad q_r = \operatorname{tr}\!\big(D_{m,R_r} M_r \Delta W_{R_r}^{\top}\big),\quad p_r = \delta_r(\Delta W)
```

```latex
c_r = \min\!\left(1,\; \frac{-q_r + \sqrt{q_r^2 - p_r\,(m_r - a_r^2)}}{p_r}\right),\qquad \Delta W \leftarrow \Big(\min_r c_r\Big)\,\Delta W
```

A solution always exists. The merge used at most ρ·a\_r, so m\_r ≤ a\_r²: c = 0 is feasible, and the square root is real.

```python
import torch

def rescale_factor(Dm, dW, Ms, allow, rows):
    """Dm, dW: (out, in+1) changes to one layer's weights this round.
    Ms[r]: (in+1, in+1) augmented second moment of task r's layer input.
    allow[r]: a_r(t), RMS allowance.  rows[r]: index of rows R_r."""
    c = 1.0
    for r, M in Ms.items():
        A, B = Dm[rows[r]], dW[rows[r]]
        AM = A @ M
        m = (AM * A).sum()
        q = (AM * B).sum()
        p = ((B @ M) * B).sum()
        a2 = allow[r] ** 2
        if p <= 0 or m + 2 * q + p <= a2:
            continue
        c = min(c, float((-q + torch.sqrt(q * q - p * (m - a2))) / p))
    return max(c, 0.0)
```

- **Cost.** With M\_r stored low-rank (top k directions plus each neuron's own variance, as in the note), each p\_r costs O(rows · n · k). Checking every 50 steps is negligible next to training.
- **Granularity.** One c per layer is the simplest choice. One scalar per owner block gives back more plasticity, but no longer has a closed form, so treat it as a refinement.
- **Soft variant.** Adding β Σ\_r max(0, δ\_r − a\_r²) to the loss reduces how often the rescale fires. Keep the rescale anyway, since it is what makes the budget a guarantee.

## End-to-end bound

The budget becomes a real end-to-end guarantee once you use the fact that ReLU is 1-Lipschitz. Your note currently calls the end-to-end prediction conservative in practice but not a guarantee. Let e\_r^l be the RMS change of task r's rows R\_r in z^l, measured against the network as it was when task r ended. Then:

```latex
e^{l}_{r} \;\le\; \mathrm{spent}^{l}_{r} \;+\; \big\|(W^{l}+D^{l})_{R_r}\big\|_2\; e^{l-1}_{r},\qquad e^{0}_{r} = 0
```

**Why it holds.** Write Δz = D h̄\_old + (W+D)(h̄\_new − h̄\_old) and apply the triangle inequality for the RMS norm. ReLU gives |h\_new − h\_old| ≤ |z\_new − z\_old| elementwise. The columns that rows R\_r still read are kept neurons with owner ≤ r, which are exactly the rows covered by e\_r^{l−1}. Freed neurons are no longer read, and D\_m has already paid for removing them. Unrolled up to the head, this bounds task r's logit change.

**How to use it.**

- Report the bound next to the measured logit change and next to the per-layer-sum predictor from Claim 2. It will be loose when spectral norms exceed 1, so the useful number is how loose.
- Optionally, choose per-layer allowances so the unrolled bound meets one end-to-end target. Lower layers then get smaller allowances, because their errors are multiplied by every layer above them.
- The guarantee holds on the distribution the statistics were taken from (N training inputs), not on test inputs. Say so whenever you state it.

## Implementation notes

Most of the code you have carries over. The new parts are the per-task moments, the masked and projected optimizer step for old rows, and the damage check.

- **Memory.** Per-task budgets need per-task moments M\_r, not only per-owner sums. The owner sums are just sums of the per-task moments. Store each one low-rank (k · n + n numbers per layer per task). For FashionMNIST the full 785 × 785 input moment is fine; use low-rank for CIFAR.
- **Staleness.** Projection changes old neurons' activations on old data, so the stored moments of the layer above go slightly stale. The drift is bounded by e\_r^l from the previous section, so the budget also limits staleness. Measure it the same way as in Claim 2: predicted against measured damage on held-out inputs.
- **Masks.** Build each layer's gradient mask once per round from the owner vector: allowed\[i, j\] = o(j) ≤ o(i), with the bias column always allowed. Freed columns drop out automatically.
- **Optimizer state.** ΔW starts at zero each round, and keep a copy of the old rows from the start of the round. A rescale leaves Adam's moments untouched, which is fine. Resetting them is an ablation, not a requirement.
- **Knobs.** τ, γ, ρ, ε (projection energy threshold) and the check interval. Choose them on a validation split taken from each task's training data. That also fixes the test-set tuning issue flagged in the note.

## Experiments and pass criteria

Run E1 first; the rest only matter if it passes. Use the note's setup throughout: Permuted-FashionMNIST, 20 tasks, widths 1/8 to 1, 3 seeds, with knobs chosen on validation.

| # | Question | Setup | Pass criterion |
| --- | --- | --- | --- |
| E1 | Does splitting the budget beat either move alone? | Sweep ρ in {0, 0.25, 0.5, 0.75, 1} at fixed τ and γ, all widths | Best interior ρ beats both ρ = 0 and ρ = 1 on ACC by more than 2 std at width ≤ 1/4; no task exceeds its lifetime cap |
| E2 | Does it close the gap the note found under the lifetime budget? | Best ρ from E1 at width 1/4 | ACC ≥ Eidetic (0.757 in the note) within 1 std, with the guarantee kept |
| E3 | Does it beat GPM at matched forgetting? | Sweep τ at best ρ against GPM's η sweep, width 1/4 | ACC above GPM's 0.783 at forgetting ≤ 0.059, GPM's lowest (both from the note) |
| E4 | How loose is the end-to-end bound? | Bound vs measured logit change, per task | Never violated on the statistics' inputs; report the looseness ratio on test inputs |
| E5 | Does E1 hold on a harder benchmark? | Split CIFAR-100, same MLP | Same criterion as E1 |

In E1, also record the best ρ at each width. The prediction from the note's results is that best ρ falls as the network narrows, because projection buys plasticity where room is short. That is a question to report, not a pass criterion.

## Open choices and what is not new

**Not new on its own.** The quadratic tr(ΔW M ΔWᵀ) is the standard input-covariance cost that the null-space family (GPM, Adam-NSCL) is built on, and the merge is compression. The candidate contribution is the accounting: one per-task lifetime budget, in RMS units, spent across two mechanisms, with an end-to-end bound. Before committing, search for that framing ("forgetting budget", "bounded forgetting", "certified forgetting").

**Open choices, defaults first:**

1. Fixed ρ (default) vs an adaptive ρ per round, which would give the budget to whichever move bought more accuracy per unit of damage last round.
2. One rescale factor per layer (default) vs one per owner block.
3. Projection preconditioner on (ε > 0, default) vs off. Off means plain gradients plus rescale, and is a useful ablation.
4. Old heads frozen (default) vs projected as well.
5. Allowance that merging leaves unused passes to projection (default, as written) vs fixed separate shares.
