# Adversarial Attacks Against ML-Based IDS

Reproducible experimental testbed evaluating unconstrained feature-space evasion, semantically constrained attacks, black-box surrogate/GAN attacks, adaptive white-box attacks, and adversarial defenses on **CIC-IDS2017**.

See [Adversarial_Attacks_ML_IDS_7Day_Plan-v2.md](Adversarial_Attacks_ML_IDS_7Day_Plan-v2.md) for the full research synthesis and [docs/MEMBER_TIMELINES.md](docs/MEMBER_TIMELINES.md) for per-member 7-day schedules, handoff gates, fail-safe cutoffs, and environment/Git handling rules.

## Team Track Ownership

| Track | Primary Modules | Deliverables |
| :--- | :--- | :--- |
| **Member 1** | `data/data_pipeline.py`, `models/wrappers.py`, `defenses/defenses.py` | Leakage-free session-grouped splits, train-only scaler/imputer, RF/ANN/CNN baselines, Hardened Ensemble |
| **Member 2** | `attacks/whitebox_attacks.py` | Unconstrained, constrained, and adaptive white-box FGSM / PGD / DeepFool attacks |
| **Member 3** | `attacks/blackbox_attacks.py`, `attacks/idsgan.py` | Shadow-trained surrogate transfer, query-limited ZOO (`1k` subset), IDSGAN (WGAN). See [docs/MEMBER3.md](docs/MEMBER3.md). |
| **Member 4** | `constraints/feature_schema.json`, `constraints/domain_constraints.py`, `constraints/realism_auditor.py` | Frozen schema, 4-step semantic projector, functional consistency audit & raw-unit epsilon table |
| **Member 5** | `tests/test_shapes.py`, `defenses/defenses.py`, `evaluation/master_benchmark.py` | Merge-gate tests, ART `AdversarialTrainer`, offline-augmented RF, Restricted-Feature models, master tables/plots |

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # PR merge gate running pytest tests/test_shapes.py
├── .gitattributes                  # Git LFS tracking for *.npy, *.npz, *.pt, *.pth, *.joblib, *.pkl
├── .gitignore                      # Ignores caches, virtualenvs, and raw CIC-IDS2017 CSVs
├── pyproject.toml                  # Pytest discovery and root pythonpath settings
├── requirements.txt                # Locked core ML/AML dependencies
├── config.py                       # Centralized paths, random seed, split ratios, and epsilon budgets
├── tests/
│   ├── test_shapes.py              # Shape, NaN/Inf, schema, and scaler-range checks
│   └── test_blackbox_attacks.py    # Member 3 unit tests (synthetic; run later)
├── notebooks/
│   └── Member3_Blackbox_Colab.ipynb
├── data/
│   ├── data_pipeline.py
│   ├── raw/                        # Local raw CIC-IDS2017 CSVs (gitignored)
│   └── frozen_splits/              # X_sample.npy (Hour 6) + frozen train/shadow/val/test splits
├── models/
│   ├── wrappers.py
│   └── checkpoints/
├── constraints/
│   ├── feature_schema.json
│   ├── domain_constraints.py
│   └── realism_auditor.py
├── attacks/
│   ├── whitebox_attacks.py
│   ├── blackbox_attacks.py         # Member 3: surrogate, ZOO, export, CLI
│   ├── idsgan.py                   # Member 3: WGAN-GP generator/critic
│   └── generated_adv/
├── defenses/
│   ├── defenses.py
│   └── hardened_models/
└── evaluation/
    ├── master_benchmark.py
    └── results/
```

## Setup & Workflow

1. **Install Git LFS and clone:**
   ```bash
   git lfs install
   git clone <repo-url>
   cd <repo-dir>
   git lfs pull
   ```

2. **Create a Python 3.10+ `.venv` with `uv` and install dependencies:**
   ```bash
   uv venv .venv --python 3.10
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

3. **Place raw CIC-IDS2017 CSV files inside `data/raw/`** (never commit raw CSVs; they are gitignored).

4. **Run the merge gate before every commit/PR to `main`:**
   ```bash
   pytest tests/test_shapes.py -v
   ```

## Experimental Guardrails

- **True-Positive-Only ASR:** Attack Success Rate is computed strictly over malicious test samples correctly classified as attacks prior to perturbation ($\mathcal{M}_{\text{TP}}$).
- **Zero Data Leakage:** Imputation (`median`) and scaling (`StandardScaler`) are fitted strictly on `X_train_main`, and `X_train_shadow` is carved from the training partition only.
- **Git LFS Hygiene:** Track large binary models/arrays with Git LFS, and avoid committing multi-gigabyte full raw/intermediate dumps if using a quota-limited remote.
