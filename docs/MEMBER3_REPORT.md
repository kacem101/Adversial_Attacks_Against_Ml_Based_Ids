# Report Section 3 — Black-Box Surrogate Transfer, ZOO & IDSGAN Evasion

**Owner:** Member 3 (Black-Box & IDSGAN Lead)
**Modules:** [`attacks/blackbox_attacks.py`](../attacks/blackbox_attacks.py), [`attacks/idsgan.py`](../attacks/idsgan.py), [`attacks/train_augmentation.py`](../attacks/train_augmentation.py), [`notebooks/Member3_Blackbox_Colab.ipynb`](../notebooks/Member3_Blackbox_Colab.ipynb), [`notebooks/Member3_train_aug_colab.ipynb`](../notebooks/Member3_train_aug_colab.ipynb), [`tests/test_blackbox_attacks.py`](../tests/test_blackbox_attacks.py), [`tests/test_train_augmentation.py`](../tests/test_train_augmentation.py)
**Execution Environment (Colab Notebooks):** `Python 3.13.18`, `torch 2.14.1+cu130` (`cuda: True`, Tesla T4)
**Artifacts:** `models/checkpoints/shadow_surrogate.{pt,json}`, `models/checkpoints/idsgan.{pt,json}`, `attacks/generated_adv/{surrogate_transfer,zoo_rf,zoo_ann,zoo_cnn,zoo_ensemble,idsgan}*`, `defenses/train_aug/m3_surrogate_{train.npy,train_y.npy,metadata.json}`

---

## 3.1 Threat Model, Data Isolation & Loaded Splits

All black-box runs operate in Member 1's `StandardScaler` space (`68` ordered features, `0 = Benign`, `1 = Attack`) using the exact split shapes verified in [`Member3_Blackbox_Colab.ipynb`](../notebooks/Member3_Blackbox_Colab.ipynb):

| Split / Asset | Shape Observed in Notebook | Role in Member 3 Pipeline |
|---|---|---|
| `X_train_shadow` / `y_train_shadow` | `(361530, 68)` | Exclusive training set for Shadow Surrogate (`X_val`/`y_val` unused) |
| `X_train_main` / `y_train_main` | `(1433391, 68)` | Malicious rows (`y == 1`) only used to train IDSGAN and craft Day-5 `rf_adv` train-only surrogate augmentation (`243,928` malicious rows) |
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

## 3.6 Train-Only Surrogate Augmentation for `rf_adv` (`X_train_main` Only)

To unblock Member 5's offline Random Forest augmentation (`defenses.defenses.train_augmented_rf`) without any validation or test leakage, [`attacks/train_augmentation.py`](../attacks/train_augmentation.py) was implemented and executed in [`Member3_train_aug_colab.ipynb`](../notebooks/Member3_train_aug_colab.ipynb) (`branch: member3/day5-train-augmentation`):

- **Strict Split Isolation:** Only `X_train_main` / `y_train_main` (`1,433,391` rows, `243,928` malicious) is loaded; `X_val`, `y_val`, `X_test`, and `X_test_mal_1k` are never accessed (`train_only = true`, `validation_data_used = false`, `test_data_used = false`). The generator uses `models/checkpoints/shadow_surrogate.pt` (`trained_on = "X_train_shadow only"`).
- **Artifact Isolation:** Outputs are written to `defenses/train_aug/` instead of `attacks/generated_adv/` so `evaluation/master_benchmark.py` and `constraints/audit_attacks.py` auto-discovery never mixes train augmentation samples with test/val evaluations.
- **Generation & Export Summary (`defenses/train_aug/m3_surrogate_metadata.json`):**

| Metric / Field | Observed Value |
|---|---|
| Generation method / budget | `shadow_surrogate_pgd` (`method="pgd"`, `epsilon=0.10`, `apply_constraints=true`, `seed=42`) |
| Selected malicious rows (`X_train_main`) | `30,000` (out of `243,928` malicious rows) |
| Skipped pre-generation (not surrogate TP) | `432` |
| Generated / Accepted / Rejected | `29,568` / `29,568` / `0` |
| Output `m3_surrogate_train.npy` | `(29568, 68)`, `float32`, `all_finite = true` (`8,042,624` bytes) |
| Output `m3_surrogate_train_y.npy` | `(29568,)`, `int64`, `label_distribution = {"1": 29568}` (`236,672` bytes) |
| Realism audit (`audit_realism`) | `overall_pass_rate = 1.0` (`immutability = 1.0`, `max_abs_drift = 0.0`, `bounds = 1.0`, `integer = 1.0`, `derived_rate = 1.0`, `non_negativity = 1.0`, `sentinel = 1.0`; `12` pre-existing `baseline_orig_violating_rows` in clean source) |
| Surrogate evasion (`shadow_surrogate.pt` only) | `46.14%` (`13,642 / 29,568` TP samples flipped to `Benign`; `max_linf_perturbation = 77.8354`) |

---

## 3.7 Unit Test & Merge-Gate Verification

- **Colab Notebook Unit Tests:**
  - `!python -m pytest tests/test_blackbox_attacks.py -v`: `25 passed, 1 warning in 6.88s` (`Python 3.13.18`, `pytest-9.2.0`). The single `UserWarning` (`ZOO expected 1000 rows in X_test_mal_1k, got 12`) is the expected guardrail triggered by the synthetic 12-row fixture in `test_zoo_interface_mocked_and_shape_preserving`.
  - `!python -m pytest tests/test_train_augmentation.py -v` (`Member3_train_aug_colab.ipynb`): `4 passed in 7.27s` (`Python 3.13.18`, `pytest-9.2.0`), verifying split isolation (`train_main` only), schema constraints, immutability preservation, metadata flags, `NaN`/`Inf` row rejection, and compatibility with `defenses.defenses.train_augmented_rf`.
- **Local Merge-Gate Check (`pytest tests/test_shapes.py -v`):**
  - `6 passed in 2.46s` (verifying directories, config invariants, frozen 68-feature schema, TP-ASR helper, `X_sample`, and frozen splits).
- **Pending Work:**
  - **Day 5 Adaptive Black-Box Runs (Optional / If Time):** Evaluate surrogate transfer and ZOO against defended models (`rf_adv`, `ann_adv`, `cnn_adv`, `restricted_*`, `ensemble_hardened`) in `defenses/hardened_models/`.
  - **Day 6–7 Finalization:** Push `defenses/train_aug/` via Git LFS + PR for Member 5, finalize slides, and integrate final numbers once `python evaluation/master_benchmark.py --eval-only` runs.
