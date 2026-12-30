# Member 5 Slides Draft (3 slides) — Real Results Only

## Slide 1 — Defenses & Metric Discipline
- All training/crafting on `X_train_main` only; **all tuning/selection on `X_val` only**; frozen test (`n=388,186`) used for evaluation only.
- 3 defenses: (1) **ART PGD-5 inoculation** with M4 domain projector + M1 balanced class weights, (2) **offline-augmented RF** (30k train-only M2 PGD **+ 29,568 M3 train-only surrogate PGD** = 59,568; no longer partial), (3) **restricted features** (drop 44 mutable/derived; keep 24 immutable).
- `ensemble_hardened` rebuilt from current defended RF/ANN/CNN via M1's `build_hardened_ensemble`.
- TP-only ASR, **paired with clean attack recall on every ASR row** (`clean_attack_recall`, `n_clean_tp`, including M3 black-box sidecars); native / transfer / black-box / adaptive kept in separate CSVs; **IDSGAN (`X_val`) separate from `X_test`**.
- Fix applied: unweighted ART loss caused recall collapse (`cnn_adv` 0.946 → 0.574); balanced loss + val-F1 selection restored recall while retaining robustness.

## Slide 2 — Clean Utility vs. Robustness (real test)
Source: `evaluation/results/master_clean_metrics.csv`

| Model | Macro-F1 | Attack Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|
| ANN baseline | 0.9605 | 0.9849 | 0.0227 | 0.99836 |
| ANN adv (PGD-5) | 0.9489 | **0.9767** | 0.0291 | 0.99725 |
| ANN restricted (12 ep) | 0.8829 | 0.9849 | 0.0819 | 0.98852 |
| CNN baseline | 0.8994 | 0.9465 | 0.0591 | 0.98883 |
| CNN adv (PGD-5) | 0.8975 | **0.9510** | 0.0617 | 0.98740 |
| CNN restricted (12 ep) | 0.8647 | 0.9644 | 0.0925 | 0.98499 |
| RF baseline / **RF adv (M2+M3)** | 0.9978 / **0.9978** | 0.9971 / **0.9968** | 0.0008 / **0.0008** | 0.99996 / **0.99997** |
| RF restricted | 0.9847 | 0.9983 | 0.0094 | 0.99928 |
| Ensemble hardened | 0.9850 | **0.9875** | 0.0071 | 0.99954 |

Old → new recall: `ann_adv` 0.9146 → **0.9767**, `cnn_adv` 0.5737 → **0.9510**, `ensemble_hardened` 0.9337 → **0.9875**. Restricted ANN/CNN retrained to M1's 12-epoch/best-val-F1 schedule (FPR ↓). `rf_adv` M2-only (partial) → M2+M3: F1 0.99779 → **0.99783**, FPR 0.00080 → **0.00075**, ANN/CNN-source transfer ASR 0.393/0.481 → **0.354/0.475**.

## Slide 3 — Non-Adaptive Transfer & M3 Black-Box (paired recall) + Waiting
Sources: `master_asr_transfer.csv` (M2 baseline attack sets; **not adaptive**), `master_asr_blackbox_val.csv` (IDSGAN, `X_val`), `master_asr_blackbox_test.csv` (surrogate transfer + ZOO, `X_test`).

| Target (X_test recall / X_val recall) | M2 ANN-source ASR | M2 CNN-source ASR | Surrogate transfer ASR (`X_test`) | IDSGAN ASR (`X_val`) |
|---|---:|---:|---:|---:|
| ANN baseline (0.985 / 0.982 val) | native 0.479 | 0.138 | 0.293 | 0.540 |
| ANN adv (0.976 / 0.976 val) | 0.172 | 0.058 | 0.018 | 0.042 |
| ANN restricted (0.985 / 0.984 val) | 0.200 | 0.076 | 0.000 | 0.000 |
| CNN baseline (0.946 / 0.950 val) | 0.195 | native 0.550 | 0.193 | 0.061 |
| CNN adv (0.952 / 0.951 val) | 0.127 | 0.383 | 0.101 | 0.098 |
| CNN restricted (0.965 / 0.960 val) | 0.189 | 0.094 | 0.000 | 0.000 |
| RF baseline (0.997 / 0.995 val) | 0.703 | 0.696 | 0.428 | 0.439 |
| **RF adv (M2+M3)** (0.996 / 0.994 val) | **0.354** | **0.475** | **0.000** | **0.000** |
| RF restricted (0.998 / 0.997 val) | 0.497 | 0.499 | 0.000 | 0.000 |
| Ensemble baseline (0.994 / 0.991 val) | 0.405 | 0.471 | 0.290 | 0.404 |
| **Ensemble hardened** (0.987 / 0.986 val) | **0.135** | **0.233** | **0.006** | **0.016** |

- ZOO (`X_test_mal_1k`, native baseline targets, recall | ASR): ANN 0.984 | 0.0071, CNN 0.944 | 0.0011, RF 0.996 | 0.0040, Ensemble 0.994 | 0.0070.
- **Adaptive (M2, valid evidence-consistent; TP-only ASR, recall paired):** ANN_adv (recall 0.977) PGD ε=0.05/0.10/0.20 = 0.029/0.029/0.053 (in-loop 0.035/0.054/0.107); CNN_adv (0.951) = 0.038/0.074/0.216 (0.047/0.065/0.211); ANN_restricted (0.985) = 0.000 all; CNN_restricted (0.964) = 0.000 all; Ensemble_hardened (0.988) = 0.025/0.022/0.044 (0.027/0.019/0.080). All 30 files match current checkpoint TP indices exactly (git regen `fb21b99`, files after checkpoints).
- **Ensemble caveat:** M2's `ensemble_hardened` adaptive attack/TP indices use `DifferentiableSubEnsemble(ann_adv, cnn_adv)` only (no `rf_adv`) per `attacks/whitebox_attacks.py`; so M5's `rf_adv` retrain does **not** outdated these files. But benchmark ensemble is RF+ANN+CNN soft-vote, so rows are "adaptive-vs-ANN+CNN subensemble, evaluated on RF+ANN+CNN ensemble" (naming/target mismatch; not invalid).
- **ANN FGSM ε=0.05 constrained anomaly:** 0.522 > unconstrained 0.260 due to M4's projection + derived-rate cascades (`Flow Bytes/s` up to +77.84σ; see M4 report and `master_epsilon_asr_curves.png`).
