# Section 5 (Draft) — Inoculation, Restricted-Feature Defense & Master Benchmark (Member 5)

**Status:** Based on real frozen-test evaluation (`n=388,186`) and real defended checkpoints trained **only on `X_train_main`**, with **all tuning/selection on `X_val`/`y_val`**. `rf_adv` is now **complete**: offline augmentation uses 30,000 train-only M2 constrained PGD samples **plus M3's 29,568 train-only surrogate PGD samples** (verified from `X_train_main`; no `X_val`/`X_test` used). M3 black-box sets are evaluated with paired recall, keeping **IDSGAN (`X_val`) separate from `X_test`**. M2 adaptive PGD sets are present and evaluated; validity/outdatedness is documented per set below (with evidence). No test data were ever used for training or checkpoint selection.

## 5.1 Scope and metric discipline
- ASR is **TP-only**: denominator = malicious samples correctly detected before attack by the **target** model; numerator = those flipped to benign.
- **Every ASR row/table pairs the ASR with the target model's clean attack recall** (`clean_attack_recall`, `n_clean_tp` columns in all `master_asr_*.csv`, including black-box sidecar rows; full-test recall also in `master_clean_metrics.csv`).
- Scenarios are kept in **separate files**: `master_asr_non_adaptive.csv` (native baseline attacks), `master_asr_transfer.csv` (non-adaptive transfer of M2 baseline ANN/CNN attack sets, source labeled separately), `master_asr_blackbox.csv` (M3 black-box), `master_asr_blackbox_val.csv` (IDSGAN, `X_val` only), `master_asr_blackbox_test.csv` (`X_test` black-box only), and `master_asr_adaptive.csv` (M2 adaptive, waiting — not reported here).
- Transfer alignment uses source TP-index files (`*_test_tp_idx.npy`, `*_mal1k_tp_idx.npy`); ASR and recall use the **target** model's own clean predictions on those aligned rows.
- Sidecar-paired M3 sets (`<stem>_orig.npy` + `<stem>_y.npy`) are evaluated on their own clean base; `subset` and `scenario` preserve split origin (`idsgan → val_malicious / blackbox_val`, `surrogate_transfer → test / blackbox_transfer`, `zoo_* → test_mal_1k / blackbox_zoo`). Provenance was verified numerically: `idsgan_orig.npy` matches 100% of `X_val` malicious rows, while `surrogate_transfer_orig.npy` and `zoo_*_orig.npy` match 100% of `X_test` rows.

## 5.2 Clean results (real, frozen test split)
Source: `evaluation/results/master_clean_metrics.csv`

| Model | Accuracy | Macro-F1 | Attack Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| RF baseline | 0.998854 | 0.997811 | 0.997138 | 0.000832 | 0.999963 |
| ANN baseline | 0.978433 | 0.960527 | 0.984889 | 0.022749 | 0.998361 |
| CNN baseline | 0.941726 | 0.899386 | 0.946464 | 0.059141 | 0.988832 |
| Ensemble baseline (RF+ANN+CNN, equal soft vote) | 0.982730 | 0.968269 | 0.993709 | 0.019281 | 0.999631 |
| **RF adv (M2 + M3 train-only)** | 0.998864 | 0.997830 | 0.996755 | 0.000750 | 0.999966 |
| **ANN adv (PGD-5 inoculation)** | 0.971789 | 0.948884 | 0.976702 | 0.029110 | 0.997252 |
| **CNN adv (PGD-5 inoculation)** | 0.940237 | 0.897481 | 0.951040 | 0.061741 | 0.987396 |
| **RF restricted** | 0.991836 | 0.984708 | 0.998336 | 0.009354 | 0.999278 |
| **ANN restricted (12 ep, best val F1)** | 0.928442 | 0.882927 | 0.984923 | 0.081903 | 0.988522 |
| **CNN restricted (12 ep, best val F1)** | 0.916298 | 0.864651 | 0.964403 | 0.092513 | 0.984985 |
| **Ensemble hardened (RF_adv+ANN_adv+CNN_adv)** | 0.992073 | 0.985014 | 0.987535 | 0.007095 | 0.999538 |

`ensemble_hardened` is rebuilt from the **current defended checkpoints** via M1's `build_hardened_ensemble()` inside `master_benchmark.py`; it has the best FPR–recall balance among hardened models (recall 0.9875, FPR 0.0071).

**RF_adv old (partial, M2 only) → new (M2 + M3):** macro-F1 `0.997791 → 0.997830`, recall `0.996905 → 0.996755`, FPR `0.000802 → 0.000750`, ROC-AUC `0.999962 → 0.999966`; non-adaptive transfer ASR `0.393 / 0.481 → 0.354 / 0.475` (ANN/CNN source, paired recall `0.9964`); black-box surrogate-transfer ASR `0.0000` (recall `0.9968`), IDSGAN ASR `0.0000` (recall `0.9944`). `ensemble_hardened` transfer ASR `0.1400 / 0.2426 → 0.1353 / 0.2331` (recall `0.9872`).

### Fixing the inoculation recall regression (validation-only diagnosis)
Preliminary `ann_adv`/`cnn_adv` lost attack recall (0.985 → 0.915, 0.946 → 0.574) because M1's `wrap_with_art()` uses **unweighted** `CrossEntropyLoss` on a ~17% attack-prevalence split, while M1 baselines used balanced class weights. Fix in M5-owned `defenses/defenses.py`: `_apply_balanced_class_weights()` sets M1's balanced weights (`counts.sum()/(2*counts)`) inside ART's `PyTorchClassifier`, and `train_adversarial_nn()` selects the best epoch by **validation macro-F1** (validation only). Starting from M1 baseline weights and inoculation on full `X_train_main` with PGD-5 (3 epochs, 45-min fallback rule; ~4.6 min ANN, ~4.6 min CNN):

| Model | Val macro-F1 | Val attack recall | Val FPR | Val TP-only constrained PGD-20 ε=0.1 ASR |
|---|---:|---:|---:|---:|
| ANN baseline | 0.9601 | 0.9818 | 0.02282 | 0.3396 |
| ANN adv (preliminary) | 0.9598 | 0.9150 | 0.00907 | 0.0349 |
| **ANN adv (fixed, selected)** | 0.9495 | 0.9760 | 0.02897 | **0.0307** |
| CNN baseline | 0.9020 | 0.9500 | 0.05887 | 0.4128 |
| CNN adv (preliminary) | 0.8316 | 0.5508 | 0.00234 | 0.0204 |
| **CNN adv (fixed, selected)** | 0.9012 | 0.9512 | 0.05976 | **0.0713** |

Selection rule (validation-only): best val macro-F1 subject to val attack recall ≥ 0.95 and val constrained PGD ASR ≤ 0.10; both preliminary checkpoints failed the recall condition.

**Test old → new (recall restored, robustness retained):**
- `ann_adv` recall 0.9146 → **0.9767**; macro-F1 0.9598 → 0.9489; FPR 0.0089 → 0.0291.
- `cnn_adv` recall 0.5737 → **0.9510**; macro-F1 0.8420 → 0.8975; FPR 0.0025 → 0.0617.
- `ensemble_hardened` recall 0.9337 → **0.9875** (0.9879 before the `rf_adv` M2+M3 update); macro-F1 0.9791 → 0.9850; FPR 0.0005 → 0.0071.

### Restricted-feature training schedule fix
Restricted ANN/CNN previously used 3 epochs (M1 baselines used 12 epochs + best validation macro-F1). `train_restricted_feature_model()` now uses M1's 12-epoch schedule (Adam lr=1e-3, weight_decay=1e-5, batch=512, balanced class weights, best val macro-F1) and drops the same 44 features (`mutable_integer` 18 + `mutable_continuous` 11 + `derived_rate` 15; 24 immutable kept). Test old (3 ep) → new (12 ep):
- `ann_restricted`: macro-F1 0.8764 → **0.8829**, recall 0.9837 → **0.9849**, FPR 0.0871 → **0.0819** (best epoch 12, val F1 0.8833).
- `cnn_restricted`: macro-F1 0.8416 → **0.8647**, recall 0.9672 → 0.9644, FPR 0.1142 → **0.0925** (best epoch 9, val F1 0.8643).

## 5.3 Native non-adaptive white-box attacks (M2 baseline-targeted; TP-only ASR + recall)
Source: `master_asr_non_adaptive.csv` (`evaluation_mode=native`, ALL-family mean over the 14 M2 attack files).

| Target (source) | Clean attack recall | Mean ASR (TP-only) |
|---|---:|---:|
| ANN baseline (ANN) | 0.9848 | 0.4786 |
| CNN baseline (CNN) | 0.9461 | 0.5498 |

Representative ε=0.10 attack rows (recall | ASR; source ANN / source CNN):

| Target | Recall | ANN-source FGSM 0.10 unconstr / constr | ANN-source PGD 0.10 unconstr / constr | CNN-source FGSM 0.10 unconstr / constr | CNN-source PGD 0.10 unconstr / constr |
|---|---:|---:|---:|---:|---:|
| ANN baseline | 0.9849 | 0.389 / 0.486 | 0.502 / 0.327 | 0.002 / 0.198 | 0.006 / 0.356 |
| ANN adv | 0.9767 | 0.286 / 0.004 | 0.392 / 0.020 | 0.059 / 0.058 | 0.045 / 0.049 |
| CNN baseline | 0.9465 | 0.143 / 0.339 | 0.219 / 0.172 | 0.795 / 0.378 | 0.799 / 0.382 |
| CNN adv | 0.9510 | 0.049 / 0.162 | 0.138 / 0.092 | 0.732 / 0.059 | 0.745 / 0.071 |
| RF baseline | 0.9971 | 0.988 / 0.416 | 1.000 / 0.416 | 1.000 / 0.397 | 1.000 / 0.396 |
| **RF adv (M2+M3)** | 0.9968 | 0.605 / 0.000 | 0.647 / 0.000 | 0.879 / 0.000 | 0.881 / 0.006 |
| **Ensemble hardened** | 0.9875 | 0.229 / 0.004 | 0.365 / 0.008 | 0.423 / 0.019 | 0.494 / 0.011 |

**Constrained vs. unconstrained (M4 evidence).** Constrained projected attacks often show *lower* ASR than unconstrained ones for defended models because post-hoc projection + derived-rate recomputation creates out-of-distribution cascades that are easy to detect (M4 measured `Flow Bytes/s` up to +77.84σ while 100% domain-valid). Conversely, the ANN-baseline FGSM ε=0.05 constrained anomaly (ASR 0.522 > unconstrained 0.260) arises from the same nonlinear cascade making the repaired sample more evasive (`docs/MEMBER4_REPORT.md`). Raw-unit ε-vs-ASR curves using M4's median |Δ Flow Duration| (ms) translation table are in `master_epsilon_asr_curves.png`.

## 5.4 Non-adaptive transfer evaluation (M2 baseline attack sets reused; source labeled)
Source: `master_asr_transfer.csv` (ALL-family mean TP-only ASR; paired clean attack recall from the same aligned subset). **Not adaptive.**

| Target model | Recall | Source = ANN baseline (ASR) | Source = CNN baseline (ASR) |
|---|---:|---:|---:|
| ANN baseline | 0.9848 | (native) 0.4786 | 0.1380 |
| ANN adv | 0.9756 | 0.1722 | 0.0579 |
| ANN restricted | 0.9848 | 0.1999 | 0.0764 |
| CNN baseline | 0.9461 | 0.1952 | (native) 0.5498 |
| CNN adv | 0.9516 | 0.1266 | 0.3831 |
| CNN restricted | 0.9651 | 0.1892 | 0.0943 |
| RF baseline | 0.9970 | 0.7034 | 0.6961 |
| **RF adv (M2+M3)** | 0.9964 | **0.3543** | **0.4751** |
| RF restricted | 0.9981 | 0.4967 | 0.4989 |
| Ensemble baseline | 0.9938 | 0.4048 | 0.4706 |
| **Ensemble hardened** | 0.9872 | **0.1353** | **0.2331** |

Observation: ANN/CNN inoculation and restriction reduce ANN-source transfer ASR substantially (e.g., ANN adv 0.172 vs 0.479 native baseline; ensemble hardened 0.135 vs 0.405 ensemble baseline), with recall preserved near baseline. CNN-source transfer against `cnn_adv` (0.383) remains elevated relative to its own native-baseline ASR (0.550) — the honest recall/robustness trade-off after fixing the recall regression. Adding M3's train-only surrogate samples reduced `rf_adv` transfer ASR (0.393 → 0.354 ANN-source; 0.481 → 0.475 CNN-source) while keeping recall at 0.996; RF remains the most transfer-vulnerable architecture against white-box-derived M2 sets.

## 5.5 M3 black-box results (real files, recall paired; X_val IDSGAN separate)

### 5.5.1 `X_val` go/no-go — IDSGAN (`master_asr_blackbox_val.csv`, `subset=val_malicious`, `scenario=blackbox_val`)
IDSGAN samples (`idsgan.npy`, 61,619 rows) are generated from malicious `X_val` for evaluation only; they are **never mixed into `X_test` results**.

| Target | Recall (`X_val` malicious) | IDSGAN TP-only ASR |
|---|---:|---:|
| ANN baseline | 0.9818 | 0.5401 |
| ANN adv | 0.9760 | 0.0422 |
| ANN restricted | 0.9837 | 0.0000 |
| CNN baseline | 0.9500 | 0.0609 |
| CNN adv | 0.9512 | 0.0983 |
| CNN restricted | 0.9596 | 0.0000 |
| RF baseline | 0.9951 | 0.4391 |
| **RF adv (M2+M3)** | 0.9944 | **0.0000** |
| RF restricted | 0.9971 | 0.0000 |
| Ensemble baseline | 0.9913 | 0.4039 |
| **Ensemble hardened** | 0.9858 | **0.0162** |

### 5.5.2 `X_test` black-box — surrogate transfer and ZOO (`master_asr_blackbox_test.csv`)
Surrogate transfer (`surrogate_transfer.npy`, 60,090 rows, `scenario=blackbox_transfer`, source `shadow_surrogate`, M_TP-aligned on `X_test`):

| Target | Recall | Surrogate-transfer TP-only ASR |
|---|---:|---:|
| ANN baseline | 0.9849 | 0.2930 |
| ANN adv | 0.9767 | 0.0177 |
| ANN restricted | 0.9849 | 0.0000 |
| CNN baseline | 0.9465 | 0.1929 |
| CNN adv | 0.9510 | 0.1014 |
| CNN restricted | 0.9644 | 0.0000 |
| RF baseline | 0.9971 | 0.4282 |
| **RF adv (M2+M3)** | 0.9968 | **0.0000** |
| RF restricted | 0.9983 | 0.0000 |
| Ensemble baseline | 0.9937 | 0.2896 |
| **Ensemble hardened** | 0.9875 | **0.0059** |

Query-limited ZOO (`zoo_{rf,ann,cnn,ensemble}.npy`, 1,000 rows each from `X_test_mal_1k`, `scenario=blackbox_zoo`, native baseline target only):

| Target (source) | Recall | ZOO TP-only ASR |
|---|---:|---:|
| ANN baseline (zoo_ann) | 0.9840 | 0.0071 |
| CNN baseline (zoo_cnn) | 0.9440 | 0.0011 |
| RF baseline (zoo_rf) | 0.9960 | 0.0040 |
| Ensemble baseline (zoo_ensemble) | 0.9940 | 0.0070 |

## 5.6 Adaptive results (M2 Day 5; validity checked)

**Files checked (30 adaptive + 5 TP-index files):** `attacks/generated_adv/{ann_adv,cnn_adv,ann_restricted,cnn_restricted,ensemble_hardened}_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` and matching `*_test_tp_idx.npy`.

**When added (git evidence):** first added in commit `4244ead` (2026-12-30 16:57:54 +0100, "feat(m2): run Day 5 adaptive PGD..."); regenerated in commit `fb21b99` (2026-12-30 21:20:11 +0100, "feat(m2): regenerate Day 5 adaptive PGD against finalized PR #19 defended models"). Working tree files are identical to committed versions (`git status` clean for these paths).

**Checkpoint-vs-file evidence:** current defended checkpoints — `ann_adv.pt` 2026-12-30 13:27:33, `cnn_adv.pt` 2026-12-30 13:27:33, `ann_restricted.pt` 2026-12-30 13:12:46, `cnn_restricted.pt` 2026-12-30 13:16:11, `rf_adv.joblib` 2026-12-30 18:37:48 (M5 retrain, M2+M3). Adaptive `.npy`/`*_test_tp_idx.npy` files are dated 2026-12-30 23:32-23:33 local (after all current checkpoints).

**TP-index / model-consistency evidence (current checkpoints, loaded with M2's own loader/mask logic):**
- `ann_adv`: current TPs = 58,690, saved `ann_adv_test_tp_idx.npy` = 58,690, exact match = **True**; all 6 adv shapes = (58690, 68).
- `cnn_adv`: 57,148 / 57,148, exact match = **True**; shapes (57148, 68).
- `ann_restricted`: 59,184 / 59,184, exact match = **True**; shapes (59184, 68).
- `cnn_restricted`: 57,951 / 57,951, exact match = **True**; shapes (57951, 68).
- `ensemble_hardened`: 58,753 / 58,753, exact match = **True**; shapes (58753, 68).

**`ensemble_hardened` / `rf_adv` dependency check (`attacks/whitebox_attacks.py`):** `run_day5_adaptive()` loads only `ann_adv.pt`, `cnn_adv.pt`, `ann_restricted.pt`, `cnn_restricted.pt` (no `rf_adv.joblib`). It builds `ensemble_hardened` as `DifferentiableSubEnsemble(loaded_torch["ann_adv"], loaded_torch["cnn_adv"])` wrapped with ART (`wrap_with_art(...)`) — **no RF component**. TP indices are computed from that same ANN+CNN subensemble (`true_positive_mask(est, X_test, y_test)`) and the PGD attack is run against that same estimator. Therefore the `ensemble_hardened` adaptive attack and TP indices **do not depend on `rf_adv`**, and M5's `rf_adv` retrain does **not** make these `ensemble_hardened` adaptive sets outdated.

**Caveat (naming/target mismatch, reported honestly):** M2's adaptive `ensemble_hardened` target is an ANN+CNN differentiable subensemble (as coded). M5's benchmark `ensemble_hardened` model is the RF+ANN+CNN soft-voting ensemble rebuilt via M1's `build_hardened_ensemble(rf_adv, ann_adv, cnn_adv)`. The adaptive rows below evaluate M2's ANN+CNN-adaptive samples against the benchmark RF+ANN+CNN ensemble (transfer-like relative to the exact attack target), not a gradient attack against the RF+ANN+CNN soft-voting model itself. This does **not** invalidate the files; it means they should be labeled as "adaptive against ANN+CNN hardened subensemble (M2 code name: ensemble_hardened), evaluated on RF+ANN+CNN hardened ensemble" unless M2 reruns against the RF+ANN+CNN target.

**Validity marking (all 30):**
| File group | Mark | Evidence |
|---|---|---|
| `ann_adv_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` | **Valid (evidence-consistent)** | TP idx exact match to current `ann_adv.pt`; regenerated after checkpoint; shape/count match. |
| `cnn_adv_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` | **Valid (evidence-consistent)** | TP idx exact match to current `cnn_adv.pt`; regenerated after checkpoint; shape/count match. |
| `ann_restricted_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` | **Valid (evidence-consistent)** | TP idx exact match to current `ann_restricted.pt` (M2 masked loader compatible); regenerated after checkpoint; shape/count match. |
| `cnn_restricted_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` | **Valid (evidence-consistent)** | TP idx exact match to current `cnn_restricted.pt`; regenerated after checkpoint; shape/count match. |
| `ensemble_hardened_pgd_eps{0.05,0.10,0.20}_adaptive{,_inloop}.npy` | **Valid for M2's ANN+CNN subensemble target; not outdated due to rf_adv** | TP idx exact match to current ANN+CNN `DifferentiableSubEnsemble`; M2 code uses no `rf_adv`; regenerated after checkpoints. Caveat: benchmark ensemble includes RF, so this is not a native gradient attack on the RF+ANN+CNN soft-voting ensemble. |

**Adaptive results (valid files only; TP-only ASR, clean recall beside every ASR; source = `master_asr_adaptive.csv` ALL rows):**

| Target | Attack | Clean recall | n_clean_TP | TP-only ASR |
|---|---|---:|---:|---:|
| ann_adv | pgd_eps0.05_adaptive | 0.9767 | 58690 | 0.0285 |
| ann_adv | pgd_eps0.05_adaptive_inloop | 0.9767 | 58690 | 0.0347 |
| ann_adv | pgd_eps0.10_adaptive | 0.9767 | 58690 | 0.0285 |
| ann_adv | pgd_eps0.10_adaptive_inloop | 0.9767 | 58690 | 0.0535 |
| ann_adv | pgd_eps0.20_adaptive | 0.9767 | 58690 | 0.0530 |
| ann_adv | pgd_eps0.20_adaptive_inloop | 0.9767 | 58690 | 0.1065 |
| ann_restricted | pgd_eps0.05_adaptive | 0.9849 | 59184 | 0.0000 |
| ann_restricted | pgd_eps0.05_adaptive_inloop | 0.9849 | 59184 | 0.0000 |
| ann_restricted | pgd_eps0.10_adaptive | 0.9849 | 59184 | 0.0000 |
| ann_restricted | pgd_eps0.10_adaptive_inloop | 0.9849 | 59184 | 0.0000 |
| ann_restricted | pgd_eps0.20_adaptive | 0.9849 | 59184 | 0.0000 |
| ann_restricted | pgd_eps0.20_adaptive_inloop | 0.9849 | 59184 | 0.0000 |
| cnn_adv | pgd_eps0.05_adaptive | 0.9510 | 57148 | 0.0378 |
| cnn_adv | pgd_eps0.05_adaptive_inloop | 0.9510 | 57148 | 0.0471 |
| cnn_adv | pgd_eps0.10_adaptive | 0.9510 | 57148 | 0.0744 |
| cnn_adv | pgd_eps0.10_adaptive_inloop | 0.9510 | 57148 | 0.0649 |
| cnn_adv | pgd_eps0.20_adaptive | 0.9510 | 57148 | 0.2155 |
| cnn_adv | pgd_eps0.20_adaptive_inloop | 0.9510 | 57148 | 0.2109 |
| cnn_restricted | pgd_eps0.05_adaptive | 0.9644 | 57951 | 0.0000 |
| cnn_restricted | pgd_eps0.05_adaptive_inloop | 0.9644 | 57951 | 0.0000 |
| cnn_restricted | pgd_eps0.10_adaptive | 0.9644 | 57951 | 0.0000 |
| cnn_restricted | pgd_eps0.10_adaptive_inloop | 0.9644 | 57951 | 0.0000 |
| cnn_restricted | pgd_eps0.20_adaptive | 0.9644 | 57951 | 0.0000 |
| cnn_restricted | pgd_eps0.20_adaptive_inloop | 0.9644 | 57951 | 0.0000 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.05_adaptive | 0.9875 | 58701 | 0.0253 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.05_adaptive_inloop | 0.9875 | 58701 | 0.0273 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.10_adaptive | 0.9875 | 58701 | 0.0217 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.10_adaptive_inloop | 0.9875 | 58701 | 0.0185 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.20_adaptive | 0.9875 | 58701 | 0.0441 |
| ensemble_hardened (M2 ANN+CNN subensemble target) | pgd_eps0.20_adaptive_inloop | 0.9875 | 58701 | 0.0802 |

## 5.7 Training details (real, train-only)
- **ANN_adv / CNN_adv:** ART `AdversarialTrainer` + M4-projected PGD-5 (`eps=0.1`, `eps_step=0.03`, `max_iter=5`, `batch_size=512`, `ratio=0.5`, `nb_epochs=3`, `projector=make_domain_projector()`), M1 balanced class weights, val-macro-F1 best-epoch selection; full `X_train_main` only.
- **RF_adv (complete):** `X_train_main` + 30,000 train-only malicious rows sampled across 14 attack families crafted with M2 `run_whitebox_attack` (PGD ε=0.1, constrained with M4 projector, ANN-baseline source) **+ M3's 29,568 train-only surrogate PGD samples** (`defenses/train_aug/m3_surrogate_train.npy`, `m3_surrogate_metadata.json`: `source_dataset=X_train_main`, `train_only=true`, `validation_data_used=false`, `test_data_used=false`; 100% immutable-key match to `X_train_main` malicious and 0 exact rows in `X_val`/`X_test`). Total 59,568 constrained train-only adversarial samples; no `X_val`/`X_test` in training.
- **Restricted RF/ANN/CNN:** 44 mutable/derived features masked to zero (shape preserved); ANN/CNN trained 12 epochs with best val macro-F1.
- **M4 projector application verified** by `tests/test_shapes.py::test_projected_attack_proxy_applies_projector` and `test_adversarial_training_uses_balanced_class_weights`.

## 5.8 Reproducibility & artifacts (Member 5)
- `.venv\Scripts\python.exe -m pytest tests/ -v` → **58 passed, 1 warning**
- `.venv\Scripts\python.exe evaluation\master_benchmark.py --eval-only` → 11 models, 154 family rows, 4,568 ASR rows
- CSVs: `master_clean_metrics.csv`, `master_family_metrics.csv`, `master_asr_tp_only.csv`, `master_asr_non_adaptive.csv`, `master_asr_transfer.csv`, `master_asr_blackbox.csv`, `master_asr_blackbox_val.csv`, `master_asr_blackbox_test.csv`, `master_asr_adaptive.csv` (waiting)
- PNGs: `master_clean_metrics.png`, `master_asr_tp_only.png`, `master_epsilon_asr_curves.png`, `master_scenario_asr_bars.png`
- JSON: `master_benchmark_summary.json`
