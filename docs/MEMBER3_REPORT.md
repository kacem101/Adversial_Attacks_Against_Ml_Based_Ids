# Report Section 3 — Black-Box Surrogate Transfer, ZOO & IDSGAN Evasion

**Owner:** Member 3 (Black-Box & IDSGAN Lead)
**Modules:** [`attacks/blackbox_attacks.py`](../attacks/blackbox_attacks.py), [`attacks/idsgan.py`](../attacks/idsgan.py), [`notebooks/Member3_Blackbox_Colab.ipynb`](../notebooks/Member3_Blackbox_Colab.ipynb), [`tests/test_blackbox_attacks.py`](../tests/test_blackbox_attacks.py)
**Execution Environment (Colab Notebook):** `Python 3.13.18`, `torch 2.14.1+cu130` (`cuda: True`)
**Artifacts:** `models/checkpoints/shadow_surrogate.{pt,json}`, `models/checkpoints/idsgan.{pt,json}`, `attacks/generated_adv/{surrogate_transfer,zoo_rf,zoo_ann,zoo_cnn,zoo_ensemble,idsgan}*`

---

## 3.1 Threat Model, Data Isolation & Loaded Splits

All black-box runs operate in Member 1's `StandardScaler` space (`68` ordered features, `0 = Benign`, `1 = Attack`) using the exact split shapes verified in [`Member3_Blackbox_Colab.ipynb`](../notebooks/Member3_Blackbox_Colab.ipynb):

| Split / Asset | Shape Observed in Notebook | Role in Member 3 Pipeline |
|---|---|---|
| `X_train_shadow` / `y_train_shadow` | `(361530, 68)` | Exclusive training set for Shadow Surrogate (`X_val`/`y_val` unused) |
| `X_train_main` / `y_train_main` | `(1433391, 68)` | Malicious rows (`y == 1`) only used to train IDSGAN |
| `X_val` / `y_val` | `(391157, 68)` | IDSGAN Day-3 Go/No-Go evaluation only (`61,619` malicious rows) |
| `X_test` / `y_test` | `(388186, 68)` | Surrogate PGD transfer evaluation (`60,090` malicious rows) |
| `X_test_mal_1k` / `y_test_mal_1k` | `(1000, 68)` | Exclusive subset for query-limited `ZooAttack` (`max_iter=50`) |

Domain constraints preserve all `24` `immutable` features verbatim, restrict generator/attack updates to the `29` mutable (`18` `mutable_integer` + `11` `mutable_continuous`) features, and deterministically recompute the `15` `derived_rate` features via Member 4's `project_adversarial_examples`. ASR is computed strictly over each model's true-positive malicious subset $\mathcal{M}_{\text{TP}}$ via `evaluation.master_benchmark.compute_tp_asr`.

---

## 3.2 Shadow Surrogate Training (`X_train_shadow` Only)

- **Notebook Output:** Loaded `TabularANN` (`Linear(68,128)-ReLU-Dropout(0.2)-Linear(128,64)-ReLU-Dropout(0.2)-Linear(64,2)`), saved `models/checkpoints/shadow_surrogate.pt`, and verified reload (`Checkpoint exists: True`, `Device: cpu`).
- **Training Summary (`shadow_surrogate.json`):** `epochs=12`, `batch_size=512`, `lr=0.001`, `seed=42`, `trained_on="X_train_shadow only"`; balanced class-weighted cross-entropy training loss decreased from `0.1393` (epoch 1) to `0.0558` (epoch 12).

---

## 3.3 Surrogate PGD Transfer Results (`X_test`, $\epsilon = 0.10$)

Recorded notebook output from `generate_surrogate_adversarial_examples(..., attack_all_malicious=True, method='pgd', epsilon=0.10, apply_constraints=True)` and `evaluate_transfer_attack(...)`:

```text
transfer {'rf': 0.4282018758970593, 'ann': 0.29296069750937787, 'cnn': 0.19292106975190337, 'ensemble': 0.2895565380493033}
transfer realism_pass_rate 1.0
```

| Evaluated Model | TP-Only ASR | Invalid Rows | Realism Pass Rate |
|---|---:|---:|---:|
| `rf` (`rf_baseline`) | 42.82% (`0.4282`) | 0 | 1.000 |
| `ann` (`ann_baseline`) | 29.30% (`0.2930`) | 0 | 1.000 |
| `cnn` (`cnn_baseline`) | 19.29% (`0.1929`) | 0 | 1.000 |
| `ensemble` (`SoftVotingEnsemble`) | 28.96% (`0.2896`) | 0 | 1.000 |

*(Note: Sidecar `surrogate_transfer.meta.json` additionally records white-box `surrogate_asr = 0.4646` (`46.46%`) over `n_samples = 60,090`. Multi-epsilon runs at $\epsilon \in \{0.05, 0.20\}$ remain optional if needed for full $\epsilon$-vs-ASR curves.)*

---

## 3.4 Query-Limited ZOO Results (`X_test_mal_1k`, `max_iter=50`)

Recorded notebook output from `run_and_evaluate_zoo(..., max_iter=50, scaler=scaler, schema=schema)`:

| Model | `n_samples` | `n_tp` | `n_invalid` | TP-Only ASR | `n_queries` | Elapsed (s) | `realism_pass_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rf` | 1,000 | 996 | 0 | 0.40% (`0.004016`) | 21,445 | 284.37 | 1.000 |
| `ann` | 1,000 | 984 | 0 | 0.71% (`0.007114`) | 20,710 | 17.46 | 0.999 |
| `cnn` | 1,000 | 944 | 0 | 0.11% (`0.001059`) | 19,880 | 20.00 | 0.999 |
| `ensemble` | 1,000 | 994 | 0 | 0.70% (`0.007042`) | 20,910 | 568.57 | 0.999 |

**Observations.** Under a strict `max_iter=50` budget ($\approx 20\text{k–}21.4\text{k}$ total queries across `1,000` flows), coordinate-wise ZOO achieves $< 1\%$ ASR across all detectors. ART `ZooAttack` ignores `mask=` during coordinate sampling (wasting probes on immutable/derived features restored post-hoc), and `abort_early=True` stops after 5 stagnant iterations. In `zoo_{ann,cnn,ensemble}`, `999/1,000` rows pass `audit_realism` (`1` row exhibits a `0.03125` float32 derived-rate quantization discrepancy).

---

## 3.5 IDSGAN (WGAN-GP) & Independent Notebook ASR Verification

- **Architecture & Training:** `IDSGANGenerator(noise_dim=16, n_immutable=24, n_generated=29, hidden_dims=[128, 128])` and `IDSGANCritic(n_features=68, hidden_dims=[128, 128])` trained for `20` epochs (`batch_size=256`, `perturb_scale=0.10`) on malicious `X_train_main` with Member 4 straight-through projection (`fake_diff + (fake - fake_diff).detach()`).
- **Notebook Day-3 Go/No-Go Output (`X_val`):**
  ```text
  passed None IDSGAN passed Day-3 go/no-go; generation may continue.
  ```
  - Checkpoint evaluation metadata (`idsgan.json`): `realism_pass_rate = 1.0`, `immutability_pass_rate = 1.0`, `mode_collapse_detected = false` (`gen_unique_ratio = 0.9352`, `delta_unique_ratio = 0.9662`, `gen_std_ratio = 1.1937`, `delta_std_ratio = 0.4740`).
- **Notebook Independent IDSGAN ASR Evaluation (reloading `idsgan_orig.npy` & `idsgan.npy`, `61,619` rows):**

| Model | `N_TP` | Successful Evasions | Saved ASR (%) | Recalculated ASR (%) |
|---|---:|---:|---:|---:|
| `rf` | 61,319 | 26,928 | 43.91% | 43.91% |
| `ann` | 60,497 | 32,677 | 54.01% | 54.01% |
| `cnn` | 58,537 | 3,563 | 6.09% | 6.09% |
| `ensemble` | 61,084 | 24,670 | 40.39% | 40.39% |

**Observations.** The saved and independently recalculated notebook ASRs match identically (`0.00%` discrepancy). IDSGAN maintains `100.0%` semantic realism (`1.0`) and non-collapsed perturbation diversity while evading `54.01%` of `ann`, `43.91%` of `rf`, and `40.39%` of the baseline ensemble (`6.09%` on `cnn`, highlighting architectural transfer differences between MLP surrogates and 1D-CNNs).

---

## 3.6 Unit Test & Merge-Gate Verification

- **Colab Notebook Unit Tests (`!python -m pytest tests/test_blackbox_attacks.py -v`):**
  - `25 passed, 1 warning in 6.88s` (`Python 3.13.18`, `pytest-9.2.0`).
  - The single `UserWarning` (`ZOO expected 1000 rows in X_test_mal_1k, got 12`) is the expected guardrail triggered by the synthetic 12-row fixture in `test_zoo_interface_mocked_and_shape_preserving`.
- **Local Merge-Gate Check (`pytest tests/test_shapes.py -v`):**
  - `6 passed in 2.46s` (verifying directories, config invariants, frozen 68-feature schema, TP-ASR helper, `X_sample`, and frozen splits).
- **Pending Work:**
  - **Day 5 Adaptive Black-Box Runs:** Evaluate surrogate transfer and ZOO against defended models (`rf_adv`, `ann_adv`, `cnn_adv`, `restricted_*`, `ensemble_hardened`) once Member 5 and Member 1 populate `defenses/hardened_models/`.
  - **Day 6–7 Finalization:** Prepare 2–3 presentation slides, merge via a scoped Member 3 branch with Git LFS, and run `python evaluation/master_benchmark.py --eval-only`.
