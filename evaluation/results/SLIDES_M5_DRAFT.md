# Member 5 Slides Draft (2–3 slides) — Real Results Only

## Slide 1 — Setup (M5)
- Frozen CIC-IDS2017 test split (n=388,186); **all training/crafting used `X_train_main` only**.
- TP-only ASR: denominator = malicious flows correctly detected before attack.
- Scenarios separated: native non-adaptive, **non-adaptive transfer** (ANN/CNN baseline attack sets evaluated on other targets, labeled by source), adaptive (pending).
- New this run: restricted models + ANN/CNN adversarial inoculation (PGD-5, M4 projector) + RF adv (partial).

## Slide 2 — Clean results (real)
Source: `evaluation/results/master_clean_metrics.csv`

| Model | Macro-F1 | Attack Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|
| RF baseline | 0.9978 | 0.9971 | 0.0008 | 0.99996 |
| ANN baseline | 0.9605 | 0.9849 | 0.0227 | 0.99836 |
| CNN baseline | 0.8994 | 0.9465 | 0.0591 | 0.98883 |
| RF adv (partial) | 0.9978 | 0.9969 | 0.0008 | 0.99996 |
| ANN adv (PGD-5) | 0.9598 | 0.9146 | 0.0089 | 0.99664 |
| CNN adv (PGD-5) | 0.8420 | 0.5737 | 0.0025 | 0.97767 |
| RF restricted | 0.9847 | 0.9983 | 0.0094 | 0.99928 |
| ANN restricted | 0.8764 | 0.9837 | 0.0871 | 0.98788 |
| CNN restricted | 0.8416 | 0.9672 | 0.1142 | 0.98073 |
| Ensemble hardened | 0.9791 | 0.9337 | 0.0005 | 0.99974 |

Takeaway: adversarial inoculation (PGD-5 fast fallback) cut FPR but hurt recall (CNN most). Restricted features keep recall but raise FPR. Utility/robustness tradeoff is real.

## Slide 3 — Transfer ASR + anomaly (real)
Source: `evaluation/results/master_asr_transfer.csv` (mean TP-only ASR, ALL family)

| Target | ANN-source transfer | CNN-source transfer |
|---|---:|---:|
| ANN baseline | native 0.479 | 0.138 |
| ANN adv | 0.226 | 0.056 |
| ANN restricted | 0.192 | 0.043 |
| CNN baseline | 0.195 | native 0.550 |
| CNN adv | 0.102 | 0.138 |
| CNN restricted | 0.166 | 0.117 |
| RF baseline | 0.703 | 0.696 |
| RF adv (partial) | 0.393 | 0.481 |
| Ensemble hardened | 0.238 | 0.156 |

- **ANN FGSM ε=0.05 anomaly:** constrained ASR 0.522 > unconstrained 0.260 because M4 projection + derived-feature recomputation creates nonlinear cascades (Flow Bytes/s up to +77.84σ) while making samples domain-valid (M4 report).
- **Still blocked:** M3 surrogate/black-box samples; M2 adaptive attacks vs defended models; restricted ANN/CNN epoch mismatch (3 vs M1’s 12) needs retrain confirmation.
