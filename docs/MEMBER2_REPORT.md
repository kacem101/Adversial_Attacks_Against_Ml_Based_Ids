# Section 2 — White-Box & Adaptive Evasion: Breaking the Glass Box

**Owner:** Member 2 (`moussakh189`)  
**Module:** `attacks/whitebox_attacks.py` · **Outputs:** `attacks/generated_adv/` (`28` Day-3 baseline + `30` Day-5 adaptive `.npy` sets + `*_tp_idx.npy` index files)

---

## 2.1 The Setup: What We Actually Tested (and Why It's Fair)

An Intrusion Detection System only fails an evasion test if it **caught the attack in the first place**. Perturbing a flow the model already missed proves nothing.

Every Attack Success Rate (ASR) in this section is measured **strictly over True-Positive malicious test flows** ($\mathcal{M}_{\text{TP}}$) via `evaluation.master_benchmark.compute_tp_asr`.

To separate **math-only vulnerability** from **real-world network vulnerability**, we ran attacks across $\epsilon \in \{0.05, 0.10, 0.20\}$ in four modes:

| Mode | What the Attacker Can Touch | Why It Matters |
| :--- | :--- | :--- |
| **Unconstrained** | All `68` scaled features freely | Shows worst-case math vulnerability (ignores packet physics) |
| **Constrained (Post-Hoc)** | `44` mutable features (`24` immutable frozen via `mutable_mask`) + M4's 4-step projector after generation | **100.0% physically valid** CICFlowMeter flows |
| **Adaptive (Post-Hoc)** | Same constrained PGD-20, regenerated directly against defended checkpoints | Tests whether defenses survive a white-box attacker |
| **Adaptive (In-Loop $L_\infty$)** | Projects **inside every PGD step** and clamps perturbation within `[-ε, +ε]` | Eliminates Day-3 derived-rate overshoot and tests a stronger iterative attacker |

### White-Box Attacks (via ART)
1. **FGSM:** Single gradient step of size $\epsilon$. Fast, blunt baseline.
2. **BIM:** 10 smaller steps (`eps_step = eps / 5`). Supported in code; PGD-20 is our primary iterative benchmark.
3. **PGD-20:** 20 iterative steps (`eps_step = eps / 10`) with random start (`num_random_init=1`) inside the $L_\infty$ $\epsilon$-ball.
4. **DeepFool:** Minimal boundary-distance attack (`max_iter=50`, `nb_grads=2`) on `X_test_mal_1k` with `clip_values=None` (preventing ART's `1,881×` step overshoot under wide `(-857.9, 1023.2)` clip bounds).

---

## 2.2 Day 3 Results: Unconstrained vs. Constrained Baselines

| Target Model | Attack | $\epsilon$ | Unconstrained ASR | Constrained ASR | Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ann_baseline`** (`n=59,182`) | FGSM | `0.05` | `25.96%` | **`52.16%`** | `+26.20 pp` |
| **`ann_baseline`** (`n=59,182`) | FGSM | `0.10` | `38.94%` | `48.58%` | `+9.64 pp` |
| **`ann_baseline`** (`n=59,182`) | FGSM | `0.20` | `65.34%` | `48.28%` | `-17.06 pp` |
| **`ann_baseline`** (`n=59,182`) | PGD-20 | `0.05` | `33.32%` | `36.75%` | `+3.43 pp` |
| **`ann_baseline`** (`n=59,182`) | PGD-20 | `0.10` | `50.16%` | `32.74%` | `-17.42 pp` |
| **`ann_baseline`** (`n=59,182`) | PGD-20 | `0.20` | `77.64%` | `35.19%` | `-42.45 pp` |
| **`ann_baseline`** (`n=984`) | DeepFool | — | **`99.19%`** | `25.81%` | **`-73.38 pp`** |
| **`cnn_baseline`** (`n=56,873`) | FGSM | `0.05` | `42.46%` | `29.86%` | `-12.60 pp` |
| **`cnn_baseline`** (`n=56,873`) | FGSM | `0.10` | `79.48%` | `37.85%` | `-41.63 pp` |
| **`cnn_baseline`** (`n=56,873`) | FGSM | `0.20` | `98.79%` | `37.46%` | `-61.33 pp` |
| **`cnn_baseline`** (`n=56,873`) | PGD-20 | `0.05` | `42.70%` | `30.43%` | `-12.27 pp` |
| **`cnn_baseline`** (`n=56,873`) | PGD-20 | `0.10` | `79.93%` | `38.22%` | `-41.71 pp` |
| **`cnn_baseline`** (`n=56,873`) | PGD-20 | `0.20` | **`99.93%`** | `30.31%` | **`-69.62 pp`** |
| **`cnn_baseline`** (`n=944`) | DeepFool | — | **`99.15%`** | `22.78%` | **`-76.37 pp`** |

---


## 2.3 Day 5 Results: Adaptive Constrained PGD-20 Against Final Defended Models

All adaptive attacks regenerate gradients directly against the finalized defended checkpoints in `defenses/hardened_models/` (`ann_restricted`/`cnn_restricted` use their masked forward pass; `ensemble_hardened` uses `DifferentiableSubEnsemble(ann_adv, cnn_adv)`):

| Defended Target | Clean TP (`n`) | $\epsilon$ | Adaptive PGD (Post-Hoc) | Adaptive PGD (In-Loop $L_\infty$) |
| :--- | :---: | :---: | :---: | :---: |
| **`ann_adv`** | `58,690` | `0.05` | `2.85%` | `3.47%` |
| **`ann_adv`** | `58,690` | `0.10` | `2.85%` | `5.35%` |
| **`ann_adv`** | `58,690` | `0.20` | `5.30%` | **`10.65%`** |
| **`cnn_adv`** | `57,148` | `0.05` | `3.78%` | `4.71%` |
| **`cnn_adv`** | `57,148` | `0.10` | `7.44%` | `6.49%` |
| **`cnn_adv`** | `57,148` | `0.20` | `21.55%` | `21.09%` |
| **`ann_restricted`** | `59,184` | `0.05` | **`0.00%`** | **`0.00%`** |
| **`ann_restricted`** | `59,184` | `0.10` | **`0.00%`** | **`0.00%`** |
| **`ann_restricted`** | `59,184` | `0.20` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `57,951` | `0.05` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `57,951` | `0.10` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `57,951` | `0.20` | **`0.00%`** | **`0.00%`** |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `58,753` | `0.05` | `5.03%` | `5.49%` |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `58,753` | `0.10` | `6.94%` | `5.84%` |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `58,753` | `0.20` | `10.58%` | **`11.11%`** |

---

## 2.4 Four Key Takeaways

1. **Unconstrained Attacks Massively Exaggerate Risk:** In raw feature space, `cnn_baseline` folds to PGD-20 `ε=0.20` (**`99.93%`**) and both baselines fold to DeepFool (**`~99.2%`**). Once constrained to valid CICFlowMeter flows (`100.0%` realism pass rate vs `0.0–1.1%` unconstrained per M4's audit), ASR drops by **42–76 percentage points** (`22.8%–38.2%` on strong attacks).
2. **The Derived-Rate Cascade (`ann_baseline` FGSM `0.05`: `26.0% → 52.2%`):** Post-hoc Step-3 rate recomputation clamps near-zero `Flow Duration` to `1 µs`, spiking `Flow Bytes/s` up to **`2.071 GB/s`** (`+77.84σ`, `1,556×` the nominal `ε = 0.05` budget)—pushing `ann_baseline` across its decision boundary unintentionally.
3. **In-Loop Projection Exposes Stronger Adaptive Risk on `ann_adv`:** At `ε = 0.20`, in-loop projected PGD achieves **`10.65%`** on `ann_adv` vs `5.30%` post-hoc (**2× stronger**), and **`11.11%`** vs `10.58%` on `ensemble_hardened`. Testing only post-hoc projection would have underestimated residual white-box risk.
4. **Hardened Defenses Deliver Strong Robustness Without Losing Recall:**
   * **Adversarial Training:** Retrained `ann_adv` keeps **`58,690`** TP flows (vs `59,182` baseline) while cutting `ε=0.20` constrained ASR from `35.19%` to `5.30%` (post-hoc) / `10.65%` (in-loop). Retrained `cnn_adv` keeps **`57,148`** TP flows (above baseline's `56,873`) and cuts `ε=0.20` ASR from `30.31%` to `21.09%–21.55%`.
   * **Restricted-Feature Masking:** Both `ann_restricted` (`59,184` TP) and `cnn_restricted` (`57,951` TP) achieve **`0.00%` adaptive ASR** across all tested budgets.
