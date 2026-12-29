# Report Section 1 — Session-Grouped Splitting, Leakage Prevention & Clean Baselines

**Owner:** Member 1 (Data, Baselines & Ensemble Lead)  
**Modules:** [data_pipeline.py](../data/data_pipeline.py), [wrappers.py](../models/wrappers.py), [train_baselines.py](../models/train_baselines.py), [defenses.py](../defenses/defenses.py) (`build_hardened_ensemble`)  
**Artifacts:** `data/frozen_splits/`, `models/checkpoints/`, `evaluation/results/baseline_clean_metrics.json`

---

## 1.1 Dataset, Labeling & Cleaning

We used the eight CIC-IDS2017 `MachineLearningCVE` daily capture CSVs (`2,830,743` non-empty rows), concatenated in memory without writing a combined raw CSV. Column names were whitespace-normalized, the duplicated `Fwd Header Length.1` header was removed, and `+inf/-inf` values (primarily rate features produced by zero-duration flows) were converted to `NaN` for train-only median imputation. Leaky identifier/protocol columns (`Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Destination Port`, `Protocol`, `Timestamp`) and the eight zero-variance CICFlowMeter columns were dropped, leaving **68 ordered numeric features**. The original attack label was retained as `attack_family` for per-family reporting, and the primary binary target was defined as `BENIGN -> 0`, any attack -> `1` (≈17% malicious prevalence).

*Caveat:* the staged `MachineLearningCVE` variant omits `Flow ID`, source/destination IP, and `Timestamp`, so exact 5-tuple session grouping is not available on these files; we therefore used a conservative contiguous-block session proxy (Section 1.3).

## 1.2 Frozen Feature Contract

The exact column order and domain metadata are frozen in [feature_schema.json](../constraints/feature_schema.json) (`schema_version 1.0.0`, `frozen: true`, `n_features = 68`). Features are partitioned into four disjoint categories: `immutable` (24), `mutable_integer` (18), `mutable_continuous` (11), and `derived_rate` (15). All exported `X_*.npy` matrices obey this order so that ART attacks, domain-constraint projection, and checkpoints share one coordinate system.

## 1.3 Leakage-Free Grouped Splitting

Contiguous flows within each `(Day, attack_family)` were grouped into blocks of 100 rows:
`group_id = Day + attack_family + contiguous_block_index`.
`GroupShuffleSplit` then partitioned **whole groups** (never individual rows) into:

| Split | Share | Rows |
|---|---:|---:|
| `train_main` | 56% | 1,433,391 |
| `train_shadow` | 14% (20% of training pool) | 361,530 |
| `val` | 15% | 391,157 |
| `test` | 15% | 388,186 |

Group-disjointness was asserted across all six split pairs, preventing near-duplicate burst flows from leaking between training, validation, and test. A fixed stratified malicious evaluation subset (`X_test_mal_1k.npy`, 1,000 rows) was frozen for slow query-limited and gradient attacks (ZOO, DeepFool).

## 1.4 Train-Only Preprocessing

Median imputation (`SimpleImputer(strategy="median")`) and `StandardScaler` were fit **exclusively on `X_train_main`** and then applied unchanged to `train_shadow`, `val`, and `test`. Fitted objects are frozen at `models/checkpoints/imputer.joblib` and `models/checkpoints/scaler.joblib`. Scaled-space ART clip bounds were taken from `X_train_main` min/max: `[-857.9366, 1023.1686]`. No test or validation statistics ever entered preprocessing.

## 1.5 Baseline Models & ART Integration

Three heterogeneous baselines were trained on `X_train_main/y_train_main` with `random_seed = 42` and frozen under `models/checkpoints/`:

- **`rf_baseline`** (`rf_baseline.joblib`): `RandomForestClassifier(n_estimators=100, max_depth=24, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1)`.
- **`ann_baseline`** (`ann_baseline.pt`): `Linear(68,128)-ReLU-Dropout(0.2)-Linear(128,64)-ReLU-Dropout(0.2)-Linear(64,2)`; Adam (`lr=1e-3`), balanced class-weighted cross-entropy, best epoch selected by `val` Macro-F1 (epoch 8, 0.9601).
- **`cnn_baseline`** (`cnn_baseline.pt`): `Conv1d(1,16,k=3)-ReLU-Conv1d(16,32,k=3)-ReLU-AdaptiveAvgPool1d(1)-Linear(32,2)`; same training/selection protocol (epoch 9, 0.9020).

`wrap_with_art` wraps sklearn models in ART `SklearnClassifier` (returning probabilities) and PyTorch models in ART `PyTorchClassifier` (`CrossEntropyLoss`, Adam, `input_shape=(68,)`, `nb_classes=2`, `clip_values` above; returning logits). `SoftVotingEnsemble` aggregates member outputs by converting logits to softmax probabilities and taking a weighted mean (equal weights by default), working identically on raw and ART-wrapped estimators. A differentiable `DifferentiableSubEnsemble` (mean ANN+CNN logits) is provided for adaptive PGD against the hardened ensemble.

## 1.6 Clean Baseline Results (held-out test, 388,186 rows)

| Model | Macro-F1 | Attack Recall (DR) | FPR | ROC-AUC |
|---|---:|---:|---:|---:|
| RF baseline | 0.9978 | 0.9971 | 0.00083 | 1.0000 |
| ANN baseline | 0.9605 | 0.9849 | 0.02275 | 0.9984 |
| 1D-CNN baseline | 0.8994 | 0.9465 | 0.05914 | 0.9888 |
| Soft-voting ensemble | 0.9683 | 0.9937 | 0.01928 | 0.9996 |

Per-family clean detection recall (test, from `family_test.npy`, grouped into the four locked reporting buckets):

| Family bucket | Attacks | RF | ANN | 1D-CNN | Ensemble |
|---|---:|---:|---:|---:|---:|
| DoS/DDoS | 45,492 | 0.9980 | 0.9902 | 0.9558 | 0.9959 |
| PortScan | 12,507 | 0.9999 | 0.9997 | 0.9874 | 0.9999 |
| Brute Force | 1,768 | 0.9774 | 0.8337 | 0.5215 | 0.9593 |
| Web/Botnet | 323 | 0.8824 | 0.4892 | 0.3715 | 0.6378 |

**Observations.** The tree-based RF achieves the strongest clean detector (Macro-F1 0.9978, 0.083% FPR) because CIC-IDS2017 burst signatures are highly separable in raw flow statistics; the equal-weight soft-voting ensemble recovers most of this performance (Attack Recall 0.9937, ROC-AUC 0.9996) while averaging heterogeneous decision boundaries that respond differently to perturbations. Neural architectures are comparatively weaker on minority families — notably Brute Force (ANN 0.8337, CNN 0.5215) and Web/Botnet (ANN 0.4892, CNN 0.3715) — which is why the locked protocol reports per-family results and restricts ASR to the true-positive malicious subset $\mathcal{M}_{\text{TP}}$ rather than averaging over high-volume DoS flows.

Full per-label and validation breakdowns are recorded in `evaluation/results/baseline_clean_metrics.json`; checkpoint architecture metadata is in `models/checkpoints/baseline_metadata.json`.

## 1.7 Hardened Ensemble Handoff & Reproducibility

Once Member 5 freezes the defended checkpoints (`rf_adv`, `ann_adv`, `cnn_adv` and restricted variants), `defenses.build_hardened_ensemble(rf_model, ann_model, cnn_model)` combines them via `SoftVotingEnsemble` with equal weights for the Day 5 adaptive/transfer benchmark. Checkpoint loading helpers (`load_baseline_models`, `load_models_from_files`, `load_torch_model`) live in `models/wrappers.py`.

Reproducibility gate:
```powershell
git lfs pull
.venv\Scripts\python -m pytest tests/test_shapes.py -v
.venv\Scripts\python -m models.train_baselines
```
