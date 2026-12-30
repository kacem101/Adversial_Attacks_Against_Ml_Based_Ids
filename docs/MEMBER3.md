# Member 3 — Black-Box Surrogate Transfer, ZOO & IDSGAN

**Owner:** Member 3 (Black-Box & IDSGAN Lead)
**Modules:** [`attacks/blackbox_attacks.py`](../attacks/blackbox_attacks.py), [`attacks/idsgan.py`](../attacks/idsgan.py)
**Artifacts:** `models/checkpoints/shadow_surrogate.pt`, `models/checkpoints/idsgan.pt`, `attacks/generated_adv/*.npy`

This document describes **how to run** the implemented code. Training, attacks, and evaluation are **not** executed until you invoke the commands below.

## Required inputs (from Member 1 & Member 4)

All feature matrices are **already imputed and StandardScaled** (fit on `X_train_main` only). Labels are binary: `0 = Benign`, `1 = Attack`. Feature width is **68** (`constraints/feature_schema.json`).

| File | Shape (approx.) | Role |
| :--- | :--- | :--- |
| `data/frozen_splits/X_train_shadow.npy` | `(n_shadow, 68)` | **Only** data used to train the shadow surrogate |
| `data/frozen_splits/y_train_shadow.npy` | `(n_shadow,)` | Shadow labels |
| `data/frozen_splits/X_train_main.npy` | `(n_main, 68)` | IDSGAN uses **malicious rows only** (`y==1`) |
| `data/frozen_splits/y_train_main.npy` | `(n_main,)` | Main-split labels |
| `data/frozen_splits/X_val.npy` / `y_val.npy` | val | IDSGAN go/no-go **evaluation only** (never training) |
| `data/frozen_splits/X_test.npy` / `y_test.npy` | test | Surrogate **transfer** evaluation |
| `data/frozen_splits/X_test_mal_1k.npy` | `(1000, 68)` | **Exclusive** ZOO subset |
| `data/frozen_splits/y_test_mal_1k.npy` | `(1000,)` | All attack labels |
| `models/checkpoints/scaler.joblib` | — | Frozen `StandardScaler` for Member 4 projection |
| `models/checkpoints/{rf,ann,cnn}_baseline.*` | — | Transfer / ZOO targets |
| `constraints/feature_schema.json` | 68 features | Immutable / mutable / derived partitions |

## Model interfaces

- Shadow surrogate: PyTorch `nn.Module` logits `(N, 2)`. Default architecture matches Member 1 `TabularANN` (`Linear(68,128)-ReLU-Dropout(0.2)-Linear(128,64)-ReLU-Dropout(0.2)-Linear(64,2)`). Hidden sizes and dropout are configurable.
- Targets: sklearn RF (`predict_proba`), PyTorch ANN/CNN, or `SoftVotingEnsemble`.
- ART wrappers: `models.wrappers.wrap_with_art` plus `as_art_classifier` for ensembles.
- Constraints: Member 4 `project_adversarial_examples` and `audit_realism`. Generator edits **mutable_integer + mutable_continuous only** (29 columns). Immutable (24) copied from the source flow; derived rates (15) recomputed by the projector.

## Dependencies

Repository `requirements.txt` plus **PyTorch** and **pandas** (used by Member 4's auditor). Colab: install torch from the official index, then `pip install -r requirements.txt`.

## Training & attack commands (run later)

From the repository root, with `.venv` active and frozen splits present:

```bash
# Shadow surrogate (shadow split only; val arrays are ignored for training)
python -m attacks.blackbox_attacks train-surrogate --epochs 12 --batch-size 512

# Transfer PGD on the surrogate, evaluate vs RF/ANN/CNN/Ensemble, export .npy
python -m attacks.blackbox_attacks transfer --epsilon 0.10 --method pgd
# Or run all config.EPSILONS ([0.05, 0.10, 0.20]) into surrogate_transfer_eps*.npy:
python -m attacks.blackbox_attacks transfer --all-epsilons --method pgd

# Query-limited ZOO on the frozen 1k malicious subset (repeat per target)
python -m attacks.blackbox_attacks zoo --max-iter 50 --model rf
python -m attacks.blackbox_attacks zoo --max-iter 50 --model ann
python -m attacks.blackbox_attacks zoo --max-iter 50 --model cnn
python -m attacks.blackbox_attacks zoo --max-iter 50 --model ensemble

# IDSGAN on malicious X_train_main, then Day-3 go/no-go on X_val
python -m attacks.blackbox_attacks train-idsgan --epochs 20
python -m attacks.blackbox_attacks eval-idsgan
```

Exit code `2` from `eval-idsgan` means **FAILED/ABORTED** (mode collapse or realism pass rate `< 50%`). Continue with surrogate transfer + ZOO; do not generate further IDSGAN sets.

## Outputs

| Path | Contents |
| :--- | :--- |
| `models/checkpoints/shadow_surrogate.pt` (+ `.json`) | Surrogate weights and hyperparameters |
| `models/checkpoints/idsgan.pt` (+ `.json`) | Generator/critic + status / fail reason |
| `attacks/generated_adv/surrogate_transfer.npy` | Transfer samples (M_TP subset) |
| `attacks/generated_adv/zoo_{rf,ann,cnn,ensemble}.npy` | ZOO samples aligned to `X_test_mal_1k` |
| `attacks/generated_adv/idsgan.npy` | IDSGAN samples (only if go/no-go passed) |
| `attacks/generated_adv/*.meta.json` | Attack name, target, n, ASR, seed, config, realism, constraint status |
| `attacks/generated_adv/*_y.npy` | Labels for Member 5 `train_augmented_rf` |
| `attacks/generated_adv/*_y_pred_{clean,adv}.npy` | Original / adversarial predictions |

Metadata is intended for Member 5's offline RF augmentation (`train_augmented_rf`).

## Evaluation metrics

- **ASR** is computed only on \(\mathcal{M}_{\text{TP}}\) via `evaluation.master_benchmark.compute_tp_asr`. Empty M_TP → ASR `0.0`.
- **Surrogate ASR** vs **transfer ASR** are reported separately.
- **Invalid** samples: non-finite rows; counted and replaced by the clean vector for ASR (treated as unsuccessful).
- **IDSGAN:** evasion ASR, `audit_realism` overall pass rate, immutability pass rate, bound/integer/derived violations, mode-collapse unique/std ratios.

## Google Colab

Use [`notebooks/Member3_Blackbox_Colab.ipynb`](../notebooks/Member3_Blackbox_Colab.ipynb). It installs dependencies, adds the repo to `sys.path`, and **imports** this package (it does not reimplement training). Upload or clone the repo so `data/frozen_splits/` and `models/checkpoints/scaler.joblib` are available. Do not open/run the notebook until you are ready to train.

## Tests (run later; not executed during implementation)

```bash
pytest tests/test_blackbox_attacks.py -v
```

Tests use **synthetic** matrices and mocks. They do not load CIC-IDS2017 frozen splits.

## Known limitations

- IDSGAN applies Member 4 projection **outside** autograd (numpy) and feeds the projected sample into the generator step via straight-through estimation (`fake_diff + (fake - fake_diff).detach()`), so forward losses match projected flows while gradients flow through the differentiable residual on mutable columns.
- Non-differentiable surrogates (RF) contribute a **constant** IDS term to the generator (WGAN critic still trains). Prefer the shadow MLP as `surrogate`.
- ART `ZooAttack` may ignore `mask=` depending on version; immutables are still restored by the projector.
- Query counting patches ART ``predict`` in-place (``instrument_query_counter``) so the estimator remains a real ART class. Do not pass ``QueryCountingEstimator`` into ``ZooAttack``.
- ZOO is query-heavy even at `max_iter=50`; keep it on `X_test_mal_1k` only.
- `X_val` is accepted by `train_shadow_surrogate` for the shared stub signature and is **not** used for fitting or model selection.
