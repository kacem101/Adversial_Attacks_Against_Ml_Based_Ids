# Realism Before Robustness: Adversarial Attacks and Domain-Constrained Defenses Against ML-Based IDS

Reproducible empirical evaluation of unconstrained feature-space evasion, formula-consistent projected attacks, black-box surrogate/ZOO/IDSGAN attacks, adaptive white-box PGD, and defenses on **CIC-IDS2017**.

**Institution:** National School of Cybersecurity (NSCS) — *École Nationale Supérieure en Cybersécurité* ([enscs.edu.dz](https://www.enscs.edu.dz/))  
**Course:** Advanced Network Architecture  |  **Supervisor:** Dr. Meghzili  |  **Date:** December 2026

> **Terminology note:** Projected adversarial flows satisfy CSV-level CICFlowMeter equations under a float32-aware tolerance (`formula-consistent`). They are **not** claimed to be live PCAP-replayable or packet-valid.

---

## Key Verified Findings

| Finding | Measured Result |
| :--- | :--- |
| **Dataset accounting** | `2,830,743` raw `MachineLearningCVE` rows − `256,479` exact duplicates = **`2,574,264` unique flows** (`68` ordered features, `14` labels, `block_size = 100`, seed `42`). |
| **Formula consistency (77 audit sets)** | Unconstrained: `0.0%–1.1%` (`649` unchanged zero-gradient ANN FGSM rows). Projected: **`100.0%`** under float32-aware tolerance (`max(1e-3·denom, 2·ε_f32·max(|z|,1)·σ)`); naive strict `1e-3` (no ULP floor) passes **`40.6%–81.7%`** on sampled sets (`max Flow Bytes/s rel. err. = 4.95%`). |
| **Clean-projection ablation** | `project(X_test, X_test)` modifies `13,542 / 388,186` (`3.49%`) rows yet flips only **`0 / 59,182`** ANN TPs, **`0 / 59,712`** ensemble TPs, `1 / 56,873` CNN TPs, and `4 / 59,918` RF TPs. |
| **White-box projection ΔASR** | Exact range across 14 paired baseline runs: **`+26.19 pp` to `−76.80 pp`**. Rises occur in 3 ANN post-hoc settings (`FGSM 0.05: +26.19`, `FGSM 0.10: +9.64`, `PGD-20 0.05: +3.43 pp`); drops of `69.6–76.8 pp` apply to 1D-CNN PGD-20 `ε = 0.20` and DeepFool. |
| **Projector clamping artifact** | Clamping negative perturbed `Flow Duration` to `0 µs` and dividing by `1 µs` produces **`2.071 GB/s`** (`+77.84σ`, `1,557× ε=0.05`, `778× ε=0.10`, `389× ε=0.20`)—a projector limitation, not real NIDS physics. |
| **Strongest single model vs. ensemble** | **`rf_adv`** (`59,568` train-only aug. rows) leads every reported clean/transfer/black-box cell (**Macro-F1 `0.9978`**, **FPR `0.075%`**, surrogate ASR `0.00%`, IDSGAN **`2 / 61,275` (`<0.01%`)**, valid transfer `0.16% / 1.04%` vs. unconstrained `70.7% / 94.0%`). **`ensemble_hardened`** raises baseline ensemble F1 (`0.9683 → 0.9850`) and cuts FPR (`1.93% → 0.71%`), retaining neural diversity against untested adaptive tree attacks. |
| **Minority-class costs (`ensemble_hardened`)** | Clean recall vs. baseline ensemble: **`FTP-Patator` `98.3% → 68.3%` `[65.4%, 71.1%]`**, **`Bot` `58.1% → 46.4%` `[40.5%, 52.4%]`**, `Infiltration` `1/4 → 0/4` `[0.0%, 49.0%]`. Adaptive in-loop `ε = 0.20` ASR: **`SSH-Patator` `86.0%` `[82.5%, 88.9%]` (`386/449`)**. |

---

## Clean Test Metrics (`X_test`, `n = 388,186`)

Source: `evaluation/results/master_clean_metrics.csv` (`60,090` malicious, `328,096` benign).

| Model | Accuracy | Macro-F1 | Attack Recall | FPR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rf_baseline` | 0.9989 | 0.9978 | 99.71% | 0.08% | 1.0000 |
| `ann_baseline` | 0.9784 | 0.9605 | 98.49% | 2.27% | 0.9984 |
| `cnn_baseline` | 0.9417 | 0.8994 | 94.65% | 5.91% | 0.9888 |
| `ensemble_baseline` | 0.9827 | 0.9683 | 99.37% | 1.93% | 0.9996 |
| **`rf_adv`** (M2 + M3 train-only aug.) | **0.9989** | **0.9978** | **99.68%** | **0.07%** | **1.0000** |
| `ann_adv` (balanced PGD-5) | 0.9718 | 0.9489 | 97.67% | 2.91% | 0.9973 |
| `cnn_adv` (balanced PGD-5) | 0.9402 | 0.8975 | 95.10% | 6.17% | 0.9874 |
| `rf_restricted` (24 immutable) | 0.9918 | 0.9847 | 99.83% | 0.94% | 0.9993 |
| `ann_restricted` (12 ep, 24 immut.) | 0.9284 | 0.8829 | 98.49% | 8.19% | 0.9885 |
| `cnn_restricted` (12 ep, 24 immut.) | 0.9163 | 0.8647 | 96.44% | 9.25% | 0.9850 |
| **`ensemble_hardened`** (3-model soft vote) | **0.9921** | **0.9850** | **98.75%** | **0.71%** | **0.9995** |

---

## Frozen 68-Feature Schema & Known Limitations

Partition in `constraints/feature_schema.json`:
- **24 immutable:** 10 TCP flags (`Fwd PSH/URG`, `FIN/SYN/RST/PSH/ACK/URG/CWE/ECE`), `Init_Win_bytes_{forward,backward}`, `min_seg_size_forward`, and **11 backward-direction features**. (`Destination Port`, `Source Port`, `Protocol`, `Flow ID`, IPs, and `Timestamp` are in `dropped_columns`.)
- **18 mutable integer** (includes `Flow Duration`, `Total Fwd Packets`, and `Fwd Header Length` with `mean = −19,130.50`, `std = 11.26 MB`).
- **11 mutable continuous** (`-1` missing-value sentinels preserved).
- **15 derived rate** (recomputed deterministically using `dur_sec = max(Flow Duration, 1.0) / 1e6`).

**Honest Limitations:**
1. **Unclipped final PGD step:** `run_inloop_projected_pgd()` clips intermediate iterations to `±ε` but leaves its final projection unclipped (`p95 L∞ = 77.84σ`).
2. **2-model adaptive ensemble target:** Adaptive ensemble PGD attacked the differentiable `ANN + CNN` subensemble (`n_TP = 58,753`), evaluated on the 3-model soft-voting ensemble (`TP = 59,341`).
3. **Float32 tolerance floor:** Low-rate `Flow Bytes/s` flows can pass `f32`-aware auditing at up to `4.95%` relative error (`6.34 B/s` floor).
4. **Schema asymmetry & split fallback:** Locking all 11 backward features assumes fixed server replies; missing 5-tuple IDs in `MachineLearningCVE` required `block_size = 100` grouping; single seed (`42`); adaptive non-differentiable attacks on `rf_adv` remain future work.

---

## Team Ownership

| Track | Member | Primary Modules |
| :--- | :--- | :--- |
| **Member 1** | Fehis Mohamed Essadek | `data/data_pipeline.py`, `models/wrappers.py`, baseline classifiers & ensemble |
| **Member 2** | Khenfri Moussa | `attacks/whitebox_attacks.py` (unconstrained, projected & adaptive PGD) |
| **Member 3** | Baghdouche Yacer | `attacks/blackbox_attacks.py`, `attacks/idsgan.py`, `attacks/train_augmentation.py` |
| **Member 4** | Belkacem Medjitna | `constraints/feature_schema.json`, `domain_constraints.py`, `realism_auditor.py`, `audit_attacks.py` |
| **Member 5** | Abdelhak Sellah | `defenses/defenses.py`, `evaluation/master_benchmark.py`, `tests/test_shapes.py` |

---

## Repository Layout

```text
.
├── .github/workflows/ci.yml        # Automated pytest merge gate
├── .gitattributes                  # Git LFS tracking (*.npy, *.pt, *.joblib)
├── config.py                       # Paths, seed (42), split ratios, epsilon budgets
├── data/
│   ├── data_pipeline.py            # MachineLearningCVE ingestion & block_size=100 splits
│   └── frozen_splits/              # X_train_main, X_train_shadow, X_val, X_test, mal_1k, sample
├── models/
│   ├── wrappers.py                 # TabularANN, TabularCNN, RF & ART wrappers
│   └── checkpoints/                # Frozen baseline checkpoints, imputer & StandardScaler
├── constraints/
│   ├── feature_schema.json         # Frozen 68-feature schema (v1.0.0)
│   ├── domain_constraints.py       # 4-step semantic projector & float32 tolerance helper
│   ├── realism_auditor.py          # Formula-consistency auditor & raw-unit delta translator
│   └── audit_attacks.py            # Audits all 77 summary rows & 960 epsilon rows
├── attacks/
│   ├── whitebox_attacks.py         # FGSM, PGD-20, DeepFool, in-loop projected PGD
│   ├── blackbox_attacks.py         # Shadow surrogate, ZOO, IDSGAN evaluation helpers
│   ├── idsgan.py                   # WGAN-GP generator & critic
│   ├── train_augmentation.py       # Train-only surrogate PGD augmentation (29,568 rows)
│   └── generated_adv/              # 64 frozen attack .npy arrays + TP-index files
├── defenses/
│   ├── defenses.py                 # Balanced PGD-5 inoculation, restricted models, RF_adv
│   ├── hardened_models/            # 6 defended checkpoints (Git LFS)
│   └── train_aug/                  # M3 train-only augmentation arrays (zero val/test overlap)
├── evaluation/
│   ├── master_benchmark.py         # TP-only ASR benchmark (11 models, 4,610 ASR rows)
│   └── results/                    # Frozen CSVs, JSON reports, and summary plots
├── scripts/
│   └── demo_defense.py             # Offline, read-only CLI demo (Row #24, auditor trap, families)
└── tests/                          # 58 unit & contract tests
```

---

## Setup & Reproducibility

```bash
# 1. Clone with Git LFS binaries (40/40 checkpoints & arrays)
git lfs install
git clone https://github.com/kacem101/Adversial_Attacks_Against_Ml_Based_Ids.git
cd Adversial_Attacks_Against_Ml_Based_Ids
git lfs pull

# 2. Create Python 3.10+ environment and install dependencies
uv venv .venv --python 3.10
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
uv pip install -r requirements.txt

# 3. Verify tests, schema audit, and master benchmark (read-only on frozen artifacts)
pytest -v                                          # 58 passed, 1 expected ZOO warning
python -m constraints.audit_attacks                # 77 summary rows, 960 epsilon rows
python evaluation/master_benchmark.py --eval-only  # 11 models, 4,610 ASR rows

# 4. Run the offline defense-day CLI demo (<2 s per mode)
python scripts/demo_defense.py --mode all
```

### Local Audit Patches Applied Since Baseline Commit `46206e8`
- `data/data_pipeline.py`: Prefers `data/raw/MachineLearningCSV/MachineLearningCVE` when present (avoiding `rglob("*.csv")` overlap with `TrafficLabelling/`) and strips header/label whitespace before deduplication. *(Not re-run against frozen splits.)*
- `attacks/whitebox_attacks.py`: Updated `_load_defended_torch` to `weights_only=True`.
- `evaluation/results/REPORT_SECTION_5_DRAFT.md`: Synced stale `4,568 → 4,610`, `58,701 → 58,753`, and removed `(waiting)` labels.

---

## Primary References

1. G. Apruzzese, M. Andreolini, L. Ferretti, M. Marchetti, and M. Colajanni, *"Modeling Realistic Adversarial Attacks Against Network Intrusion Detection Systems,"* *Digital Threats: Research and Practice*, vol. 3, no. 3, 2022.
2. G. Apruzzese, H. S. Anderson, S. Dambra, D. Freeman, F. Pierazzi, and K. A. Roundy, *"'Real Attackers Don't Compute Gradients': Bridging the Gap Between Adversarial ML Research and Practice,"* *Proc. 1st IEEE SaTML*, 2023.
3. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization (CIC-IDS2017),"* *Proc. ICISSP*, 2018.
4. I. J. Goodfellow, J. Shlens, and C. Szegedy, *"Explaining and Harnessing Adversarial Examples,"* *Proc. ICLR*, 2015.
5. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, *"Towards Deep Learning Models Resistant to Adversarial Attacks,"* *Proc. ICLR*, 2018.
6. Z. Lin, Y. Shi, and Z. Xue, *"IDSGAN: Generative Adversarial Networks for Attack Generation Against Intrusion Detection,"* *Proc. PAKDD*, 2022.
7. P.-Y. Chen, H. Zhang, Y. Sharma, J. Yi, and C.-J. Hsieh, *"ZOO: Zeroth Order Optimization Based Black-Box Attacks to Deep Neural Networks Without Training Substitute Models,"* *Proc. ACM AISec*, 2017.
8. S.-M. Moosavi-Dezfooli, A. Fawzi, and P. Frossard, *"DeepFool: A Simple and Accurate Method to Fool Deep Neural Networks,"* *Proc. IEEE CVPR*, 2016.
9. M.-I. Nicolae et al., *"Adversarial Robustness Toolbox v1.20,"* *arXiv:1807.01069*, 2018–2024.
