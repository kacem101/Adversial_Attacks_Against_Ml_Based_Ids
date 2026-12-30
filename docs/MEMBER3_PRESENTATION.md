# Member 3 Presentation Slides (4 Slides) — Black-Box Attacks, IDSGAN & Train-Only Augmentation

**Presenter:** Member 3 (Yacer — Black-Box & IDSGAN Lead)  
**Source Report:** [`docs/MEMBER3_REPORT.md`](MEMBER3_REPORT.md)

---

## Slide 1 — Black-Box Threat Model, Data Isolation & Shadow Surrogate

**Goal:** Evade baseline NIDS detectors (`RF`, `ANN`, `CNN`, `SoftVotingEnsemble`) without white-box access to target weights or gradients, while enforcing 100% CICFlowMeter domain validity.

- **Strict Split Isolation (Zero Leakage):**
  - `X_train_shadow` (`361,530 × 68`): Exclusive training split for the Shadow Surrogate (`X_val` unused).
  - `X_train_main` (`1,433,391 × 68`): Malicious rows (`y == 1`) only used to train **IDSGAN** and craft Day-5 **`rf_adv` augmentation**.
  - `X_val` (`391,157 × 68`): **IDSGAN** Day-3 Go/No-Go evaluation only (`61,619` malicious rows; never mixed with `X_test`).
  - `X_test` (`388,186 × 68`): **Surrogate PGD Transfer** evaluation (`60,090` malicious rows).
  - `X_test_mal_1k` (`1,000 × 68`): Exclusive subset for query-limited **ZOO**.
- **Domain Constraints (Member 4 Projector):**
  - `24` **immutable** features preserved verbatim (`0.0` drift); attacks perturb only `29` **mutable** features (`18` integer + `11` continuous), and `15` **derived-rate** features are deterministically recomputed.
- **Shadow Surrogate (`shadow_surrogate.pt`):**
  - `TabularANN` (`68 → 128 → 64 → 2`), 12 epochs, balanced class-weighted Cross-Entropy (`loss: 0.1393 → 0.0558`, `seed=42`).

> **Speaker Note:** Emphasize that the surrogate only sees `X_train_shadow`, never `X_train_main` or `X_test`, mirroring a realistic attacker who collects independent traffic rather than peeking at the defender's training or test sets.

---

## Slide 2 — Surrogate PGD Transfer vs. Query-Limited ZOO (`X_test` & `X_test_mal_1k`)

**Metric:** TP-only Attack Success Rate ($\text{ASR}$ over $\mathcal{M}_{\text{TP}}$, where `y_true == 1` and clean target predicts `1`).

| Target Model | Surrogate PGD Transfer (`X_test`, $\epsilon=0.10$, `n=60,090`) | Transfer Realism | Query-Limited ZOO (`X_test_mal_1k`, `max_iter=50`) | ZOO Queries | ZOO Realism |
|---|---:|---:|---:|---:|---:|
| `rf_baseline` | **42.82%** | `1.000` | 0.40% (`n_tp=996`) | 21,445 | `1.000` |
| `ann_baseline` | **29.30%** | `1.000` | 0.71% (`n_tp=984`) | 20,710 | `0.999` |
| `cnn_baseline` | **19.29%** | `1.000` | 0.11% (`n_tp=944`) | 19,880 | `0.999` |
| `ensemble` (soft-vote) | **28.96%** | `1.000` | 0.70% (`n_tp=994`) | 20,910 | `0.999` |

- **Key Finding #1 (Transfer > ZOO under query limits):** Without querying the target at all, surrogate PGD evades **42.82%** of `RF` and **28.96%** of the baseline ensemble (`46.46%` white-box on the surrogate itself).
- **Key Finding #2 (Why ZOO stalls at < 1%):** Under `max_iter=50` (~20k–21.4k queries), ART `ZooAttack` ignores `mask=` during coordinate sampling (wasting probes on immutable/derived features restored post-hoc) and triggers `abort_early=True` after 5 stagnant iterations.
- **Float32 Quantization Note:** The single `1/1,000` realism discrepancy in `zoo_{ann,cnn,ensemble}` (`0.999`) is a `0.03125` `float32` derived-rate rounding artifact—not a constraint bug.

> **Speaker Note:** Contrast the operational cost: ZOO spends ~20k queries (and up to `568.6s` on the ensemble) for `< 1%` ASR, whereas offline surrogate transfer achieves up to `42.82%` ASR with zero target queries and `100%` realism.

---

## Slide 3 — Constrained IDSGAN (WGAN-GP) Evasion & Mode-Collapse Gate

**Design:** `IDSGANGenerator` (`noise_dim=16 + 24 immutables → 29 mutable residuals`, `perturb_scale=0.10`) + `IDSGANCritic` trained for `20` epochs on malicious `X_train_main` with Member 4 **straight-through projection** (`fake_diff + (fake - fake_diff).detach()`).

- **Day-3 Go/No-Go Audit on `X_val` (`61,619` malicious flows) — PASSED:**
  - `realism_pass_rate = 1.000` | `immutability_pass_rate = 1.000`
  - `mode_collapse_detected = false` (`gen_unique_ratio = 0.9352`, `delta_unique_ratio = 0.9662`, `gen_std_ratio = 1.1937`, `delta_std_ratio = 0.4740`)

| Target Model (`X_val`, `61,619` rows) | `N_TP` | Successful Evasions | Saved ASR | Recalculated ASR |
|---|---:|---:|---:|---:|
| `ann_baseline` | 60,497 | 32,677 | **54.01%** | 54.01% |
| `rf_baseline` | 61,319 | 26,928 | **43.91%** | 43.91% |
| `ensemble` (soft-vote) | 61,084 | 24,670 | **40.39%** | 40.39% |
| `cnn_baseline` | 58,537 | 3,563 | **6.09%** | 6.09% |

- **Takeaway:** IDSGAN achieves higher evasion than PGD transfer on `ANN` (`54.01%`), `RF` (`43.91%`), and `Ensemble` (`40.39%`) with `100%` domain realism, while `1D-CNN` resists MLP-guided GAN perturbations (`6.09%`), showing strong cross-architecture diversity.

> **Speaker Note:** Highlight that `idsgan.npy` is explicitly tagged `subset=val_malicious / scenario=blackbox_val` in `master_benchmark.py` so it is never conflated with `X_test` results.

---

## Slide 4 — Day-5 Train-Only Augmentation (`rf_adv`) & Verification Summary

**Objective:** Supply Member 5's `train_augmented_rf()` with leakage-free black-box adversarial training examples via [`attacks/train_augmentation.py`](../attacks/train_augmentation.py).

- **Delivered Artifacts (`defenses/train_aug/` — isolated from `attacks/generated_adv/`):**
  - `m3_surrogate_train.npy`: `(29568, 68)`, `float32`, `all_finite = true` (`8.04 MB`)
  - `m3_surrogate_train_y.npy`: `(29568,)`, `int64`, `label_distribution = {"1": 29568}`
  - `m3_surrogate_metadata.json`: `train_only = true`, `validation_data_used = false`, `test_data_used = false`
- **Generation & Realism Metrics (`seed=42`, `method="pgd"`, $\epsilon=0.10$):**
  - Sampled `30,000` from `243,928` malicious rows in `X_train_main` (`432` non-TP skipped pre-generation) $\rightarrow$ **`29,568` generated & accepted, `0` rejected**.
  - **`1.000` realism pass rate** (`immutability = 1.0`, `max_abs_drift = 0.0`, `0` bound/integer/derived-rate violations) and **`46.14%`** surrogate evasion (`13,642 / 29,568`).
- **Verification & Test Suite Status:**
  - `tests/test_blackbox_attacks.py`: **25 passed** (Colab, `pytest-9.2.0`).
  - `tests/test_train_augmentation.py`: **4 passed** (Colab — enforces split isolation, constraints, `NaN`/`Inf` rejection, and `train_augmented_rf` compatibility).
  - `tests/test_shapes.py`: **6 passed** (merge-gate schema & split integrity).

> **Speaker Note:** Emphasize the defense-in-depth handoff: storing `m3_surrogate_train*.npy` in `defenses/train_aug/` prevents benchmark auto-discovery from scoring training data, while giving `rf_adv` realistic surrogate-crafted adversarial flows without touching `X_val` or `X_test`.
