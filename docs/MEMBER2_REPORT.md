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

## 2.3 Day 5 Results: Adaptive Constrained PGD-20 Against Defended Models

All adaptive attacks regenerate gradients directly against the frozen defended checkpoints in `defenses/hardened_models/` (`ann_restricted`/`cnn_restricted` use their masked forward pass; `ensemble_hardened` uses `DifferentiableSubEnsemble(ann_adv, cnn_adv)`):

| Defended Target | Clean TP (`n`) | $\epsilon$ | Adaptive PGD (Post-Hoc) | Adaptive PGD (In-Loop $L_\infty$) |
| :--- | :---: | :---: | :---: | :---: |
| **`ann_adv`** | `54,956` | `0.05` | `4.24%` | `3.12%` |
| **`ann_adv`** | `54,956` | `0.10` | `3.69%` | `5.61%` |
| **`ann_adv`** | `54,956` | `0.20` | `8.50%` | **`24.24%`** |
| **`cnn_adv`** | `34,476` | `0.05` | `1.17%` | `0.38%` |
| **`cnn_adv`** | `34,476` | `0.10` | `2.53%` | `2.29%` |
| **`cnn_adv`** | `34,476` | `0.20` | `4.35%` | `3.57%` |
| **`ann_restricted`** | `59,108` | `0.05` | **`0.00%`** | **`0.00%`** |
| **`ann_restricted`** | `59,108` | `0.10` | **`0.00%`** | **`0.00%`** |
| **`ann_restricted`** | `59,108` | `0.20` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `58,120` | `0.05` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `58,120` | `0.10` | **`0.00%`** | **`0.00%`** |
| **`cnn_restricted`** | `58,120` | `0.20` | **`0.00%`** | **`0.00%`** |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `52,670` | `0.05` | `5.30%` | `4.10%` |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `52,670` | `0.10` | `5.01%` | `4.39%` |
| **`ensemble_hardened`** (ANN+CNN surrogate) | `52,670` | `0.20` | `13.52%` | **`21.95%`** |

---

## 2.4 Four Key Takeaways

1. **Unconstrained Attacks Massively Exaggerate Risk:** In raw feature space, `cnn_baseline` folds to PGD-20 `ε=0.20` (**`99.93%`**) and both baselines fold to DeepFool (**`~99.2%`**). Once constrained to valid CICFlowMeter flows (`100.0%` realism pass rate vs `0.0–1.1%` unconstrained per M4's audit), ASR drops by **42–76 percentage points** (`22.8%–38.2%` on strong attacks).
2. **The Derived-Rate Cascade (`ann_baseline` FGSM `0.05`: `26.0% → 52.2%`):** Post-hoc Step-3 rate recomputation clamps near-zero `Flow Duration` to `1 µs`, spiking `Flow Bytes/s` up to **`2.071 GB/s`** (`+77.84σ`, `1,556×` the nominal `ε = 0.05` budget)—pushing `ann_baseline` across its decision boundary unintentionally.
3. **In-Loop Projection Is a Stronger Adaptive Test at Larger Budgets:** On `ann_adv` (`ε = 0.20`), in-loop projected PGD achieves **`24.24%`** vs `8.50%` post-hoc (nearly **3× stronger**). On `ensemble_hardened` (`ε = 0.20`), in-loop reaches **`21.95%`** vs `13.52%` post-hoc. Evaluating only post-hoc projection would have underestimated residual white-box risk.
4. **Defense Trade-Offs Are Sharp and Measurable:**
   * **Adversarial Training:** Cuts `ann_adv` ASR sharply (`35.19% → 8.50%` post-hoc) and cuts `cnn_adv` ASR to `0.38%–4.35%`, though `cnn_adv` trades away substantial clean detection coverage (`56,873 → 34,476` TP flows).
   * **Restricted-Feature Masking:** Both `ann_restricted` and `cnn_restricted` achieve **`0.00%` adaptive ASR** while retaining near-baseline TP coverage (`59,108` and `58,120`).
   