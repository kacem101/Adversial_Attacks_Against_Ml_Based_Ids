# Section 5 (Draft) — Inoculation, Restricted-Feature Defense & Master Benchmark (Member 5)

**Status:** Based on real frozen-test evaluation (`n=388,186`) and real defended checkpoints trained **only on `X_train_main`**, with **all tuning/selection on `X_val`/`y_val`**. `rf_adv` is **partial** (train-only M2 constrained PGD samples; no M3 surrogate samples). Adaptive and M3 black-box attack sets are **missing**; no adaptive ASR is claimed. No test data were ever used for training or checkpoint selection.

## 5.1 Scope and metric discipline
- ASR is **TP-only**: denominator = malicious samples correctly detected before attack by the **target** model; numerator = those flipped to benign.
- **Every ASR row/table pairs the ASR with the target model's clean attack recall** (`clean_attack_recall` column in all `master_asr_*.csv`; recall on the aligned clean subset; full-test recall also in `master_clean_metrics.csv`).
- Scenarios are kept in **separate files**: `master_asr_non_adaptive.csv` (native baseline attacks), `master_asr_transfer.csv` (non-adaptive transfer of M2 baseline ANN/CNN attack sets, source labeled separately), `master_asr_adaptive.csv` (currently empty, awaiting M2).
- Transfer alignment uses source TP-index files (`*_test_tp_idx.npy`, `*_mal1k_tp_idx.npy`); ASR and recall use the **target** model's own clean predictions on those aligned rows.

## 5.2 Clean results (real, frozen test split)
Source: `evaluation/results/master_clean_metrics.csv`

| Model | Accuracy | Macro-F1 | Attack Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| RF baseline | 0.998854 | 0.997811 | 0.997138 | 0.000832 | 0.999963 |
| ANN baseline | 0.978433 | 0.960527 | 0.984889 | 0.022749 | 0.998361 |
| CNN baseline | 0.941726 | 0.899386 | 0.946464 | 0.059141 | 0.988832 |
| Ensemble baseline (RF+ANN+CNN, equal soft vote) | 0.982730 | 0.968269 | 0.993709 | 0.019281 | 0.999631 |
| **RF adv (partial)** | 0.998843 | 0.997791 | 0.996905 | 0.000802 | 0.999962 |
| **ANN adv (PGD-5 inoculation)** | 0.971789 | 0.948884 | 0.976702 | 0.029110 | 0.997252 |
| **CNN adv (PGD-5 inoculation)** | 0.940237 | 0.897481 | 0.951040 | 0.061741 | 0.987396 |
| **RF restricted** | 0.991836 | 0.984708 | 0.998336 | 0.009354 | 0.999278 |
| **ANN restricted (12 ep, best val F1)** | 0.928442 | 0.882927 | 0.984923 | 0.081903 | 0.988522 |
| **CNN restricted (12 ep, best val F1)** | 0.916298 | 0.864651 | 0.964403 | 0.092513 | 0.984985 |
| **Ensemble hardened (RF_adv+ANN_adv+CNN_adv)** | 0.992097 | 0.985061 | 0.987885 | 0.007132 | 0.999542 |

`ensemble_hardened` is rebuilt from the **current defended checkpoints** via M1's `build_hardened_ensemble()` inside `master_benchmark.py`; it has the best FPR–recall balance among hardened models (recall 0.9879, FPR 0.0071).

### Fixing the inoculation recall regression (validation-only diagnosis)
Preliminary `ann_adv`/`cnn_adv` lost attack recall (0.985 → 0.915, 0.946 → 0.574) because M1's `wrap_with_art()` uses **unweighted** `CrossEntropyLoss` on a ~17% attack-prevalence split, while M1 baselines used balanced class weights. On imbalanced data with 50% heavily projected adversarial batches, unweighted training pushed the decision boundary toward benign (recall collapse, FPR collapse). Fix in M5-owned `defenses/defenses.py`: `_apply_balanced_class_weights()` sets M1's balanced weights (`counts.sum()/(2*counts)`) inside ART's `PyTorchClassifier`, and `train_adversarial_nn()` selects the best epoch by **validation macro-F1** (validation only). Starting from M1 baseline weights and inoculation on full `X_train_main` with PGD-5 (3 epochs, 45-min fallback rule; ~4.6 min ANN, ~4.6 min CNN):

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
- `ann_adv` recall 0.9146 → **0.9767**; macro-F1 0.9598 → 0.9489; FPR 0.0089 → 0.0291; ROC-AUC 0.9966 → 0.9973.
- `cnn_adv` recall 0.5737 → **0.9510**; macro-F1 0.8420 → 0.8975; FPR 0.0025 → 0.0617; ROC-AUC 0.9777 → 0.9874.
- `ensemble_hardened` recall 0.9337 → **0.9879**; macro-F1 0.9791 → 0.9851; FPR 0.0005 → 0.0071.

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
| RF adv (partial) | 0.9969 | 0.691 / 0.000 | 0.748 / 0.000 | 0.980 / 0.000 | 0.911 / 0.012 |
| Ensemble hardened | 0.9879 | 0.244 / 0.007 | 0.371 / 0.008 | 0.533 / 0.022 | 0.522 / 0.014 |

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
| RF adv (partial) | 0.9966 | 0.3927 | 0.4809 |
| RF restricted | 0.9981 | 0.4967 | 0.4989 |
| Ensemble baseline | 0.9938 | 0.4048 | 0.4707 |
| Ensemble hardened | 0.9875 | 0.1400 | 0.2426 |

Observation: ANN/CNN inoculation and restriction reduce ANN-source transfer ASR substantially (e.g., ANN adv 0.172 vs 0.479 native baseline; ensemble hardened 0.140 vs 0.405 ensemble baseline), with recall preserved near baseline. CNN-source transfer against `cnn_adv` (0.383) remains elevated relative to its own native-baseline ASR (0.550) and is higher than the earlier collapsed checkpoint (0.137 at recall 0.574) — this is the honest recall/robustness trade-off after fixing the recall regression. RF models remain the most transfer-vulnerable architecture (`rf_adv` partial: 0.393 / 0.481 at recall 0.997).

## 5.5 Adaptive results and checkpoint provenance
- `master_asr_adaptive.csv` contains **0 rows**: M2 has not generated adaptive `.npy` sets in `attacks/generated_adv/` (`run_day5_adaptive()` exists in M2's code but has not been run/delivered).
- **Checkpoint staleness warning:** `ann_adv.pt`, `cnn_adv.pt`, `ann_restricted.pt`, and `cnn_restricted.pt` were **retrained/replaced in this pass**. Any adaptive attack set generated earlier against the preliminary `ann_adv`/`cnn_adv`/`ann_restricted`/`cnn_restricted` checkpoints is **outdated and must not be reported as adaptive robustness for the current checkpoints**. M2 must regenerate adaptive sets against the current frozen checkpoints (and re-run `build_hardened_ensemble` surrogate of current `ann_adv`+`cnn_adv` for `ensemble_hardened`).
- M3 black-box sets (surrogate transfer, ZOO, IDSGAN) are **missing**: `attacks/blackbox_attacks.py` still raises `NotImplementedError`, and no M3 `.npy` files exist.

## 5.6 Training details (real, train-only)
- **ANN_adv / CNN_adv:** ART `AdversarialTrainer` + M4-projected PGD-5 (`eps=0.1`, `eps_step=0.03`, `max_iter=5`, `batch_size=512`, `ratio=0.5`, `nb_epochs=3`, `projector=make_domain_projector()`), M1 balanced class weights, val-macro-F1 best-epoch selection; full `X_train_main` only.
- **RF_adv (PARTIAL):** `X_train_main` + 30,000 train-only malicious rows sampled across 14 attack families, crafted with M2 `run_whitebox_attack` (PGD, ε=0.1, constrained with M4 projector, ANN-baseline source). No M3 surrogate/black-box samples yet; **label as partial**.
- **Restricted RF/ANN/CNN:** 44 mutable/derived features masked to zero (shape preserved); ANN/CNN trained 12 epochs with best val macro-F1.
- **M4 projector application verified** by `tests/test_shapes.py::test_projected_attack_proxy_applies_projector` and `test_adversarial_training_uses_balanced_class_weights`.

## 5.7 Reproducibility & artifacts (Member 5)
- `.venv\Scripts\python.exe -m pytest tests/ -v` → **26 passed**
- `.venv\Scripts\python.exe evaluation\master_benchmark.py --eval-only` → 11 models, 154 family rows, 4,224 ASR rows
- CSVs: `master_clean_metrics.csv`, `master_family_metrics.csv`, `master_asr_tp_only.csv`, `master_asr_non_adaptive.csv`, `master_asr_transfer.csv`, `master_asr_adaptive.csv` (empty)
- PNGs: `master_clean_metrics.png`, `master_asr_tp_only.png`, `master_epsilon_asr_curves.png`, `master_scenario_asr_bars.png`
- JSON: `master_benchmark_summary.json`
