# Per-Member 7-Day Timeline, Requirements & Operational Handling Guide

This operational handbook maps the 7-day execution schedule, handoff gates, environment management (`uv`), Git/LFS workflows, and fail-safe cutoffs from [Adversarial_Attacks_ML_IDS_7Day_Plan-v2.md](../Adversarial_Attacks_ML_IDS_7Day_Plan-v2.md) to each of the five team members.

---

## 1. Shared Environment, Requirements & Git Handling Rules (All Members)

### 1.1 Python Virtual Environment & Dependencies (`uv`)
All members must isolate dependencies inside `.venv/` using `uv` (never install project dependencies globally or commit `.venv/`):

```powershell
# 1. Create the virtual environment at repo root
uv venv .venv --python 3.10

# 2. Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1
# Or Linux/macOS:
# source .venv/bin/activate

# 3. Install locked requirements
uv pip install -r requirements.txt
```

- **Handling requirement updates:** Core packages live in [requirements.txt](../requirements.txt). Keep `numpy>=1.26.0,<2.0.0` to maintain binary compatibility with `torch` and `adversarial-robustness-toolbox`. Before adding or bumping any dependency, verify locally in `.venv`, run `pytest tests/test_shapes.py -v`, and coordinate with all members.
- **GPU workloads:** Local Windows machines without CUDA (`torch+cpu`) should run heavy WGAN training (`IDSGAN`), `ZooAttack`, and `AdversarialTrainer` PGD loops on Google Colab T4 or a CUDA workstation while keeping paths aligned with [config.py](../config.py).

### 1.2 Git, Git LFS & `.gitignore` Handling
- **Branch discipline:** Never commit directly to `main`. Create scoped branches per member/milestone (e.g., `m1/day1-schema-sample`, `m2/day3-whitebox`, `m4/day2-constraints`).
- **Git LFS rules ([.gitattributes](../.gitattributes)):** `*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.joblib`, and `*.pkl` are LFS-tracked. After cloning or switching machines, run:
  ```bash
  git lfs install
  git lfs pull
  ```
- **Quota hygiene:** Do **not** commit multi-gigabyte raw CSVs or full multi-million-row intermediate arrays. Keep LFS commits limited to compact frozen artifacts (`X_sample.npy`, `X_test_mal_1k.npy`, checkpoints, compact attack outputs) and regenerate full splits deterministically via `data/data_pipeline.py` (or share large splits out-of-band).
- **Never commit ignored artifacts ([.gitignore](../.gitignore)):** `.venv/`, `__pycache__/`, `data/raw/*` (CIC-IDS2017 CSVs), `*.pcap`, and ad-hoc `*.csv` files outside `evaluation/results/` must stay untracked. Always check `git status` before `git add`.
- **Mandatory PR Merge Gate:** Every merge into `main` must pass `pytest tests/test_shapes.py -v` (enforced locally and by [ci.yml](../.github/workflows/ci.yml)).

### 1.3 Locked Methodological Guardrails
1. **Primary Task & ASR Definition:** Binary classification (`0 = Benign`, `1 = Attack`) plus per-attack-family reporting (`DoS/DDoS`, `PortScan`, `Brute Force`, `Web/Botnet`). Compute Attack Success Rate (ASR) **strictly on true-positive malicious test samples** ($\mathcal{M}_{\text{TP}} = \{i : y_i = 1 \land f(x_i) = 1\}$) using `evaluation.master_benchmark.compute_tp_asr`.
2. **Leakage-Free Splitting & Scaling:** Prefer **intra-day session-grouped splitting** (grouping contiguous flows by `(Day, Src IP, Dst IP, Attack Label)` stratified by attack family) over naive cross-day splitting so all CIC-IDS2017 attack families appear across `train_main` (`56%`), `train_shadow` (`14%`), `val` (`15%`), and `test` (`15%`). Fit median imputer and `StandardScaler` **strictly on `X_train_main`**.
3. **Adaptive vs. Non-Adaptive:** Separate **Non-Adaptive Transfer ASR** (attacks crafted on unhardened baselines) from **Adaptive White-Box ASR** (attacks regenerated directly against defended checkpoints on Day 5).
4. **Raw-Unit Reporting:** Report every scaled budget ($\epsilon \in \{0.05, 0.10, 0.20\}$) in raw physical units (`bytes`, `packets`, `ms`).

---

## 2. Master Gate & Handoff Schedule

| Gate | Deadline | Mandatory Condition to Pass | Critical Handoff |
| :--- | :--- | :--- | :--- |
| **Hour-6 Unblock** | Day 1, Hour 6 | Feature list & [feature_schema.json](../constraints/feature_schema.json) frozen; `X_sample.npy` (2k) & `y_sample.npy` pushed | M1 + M4 unblock M2, M3, M5 |
| **Gate 1** | End of Day 1 | `pytest tests/test_shapes.py -v` passes on `X_sample.npy`; all feature categories populated | All members ready on `main` |
| **Gate 2 (Hard Freeze)** | End of Day 2 | Full splits (`56/14/15/15`), `X_test_mal_1k.npy`, `StandardScaler`, baseline checkpoints, and `domain_constraints.py` frozen | M1 -> M3 (`shadow`), M1/M4 -> M2/M5 |
| **Gate 3 (Go/No-Go)** | End of Day 3 | Baseline attacks exported; IDSGAN evaluated on `X_val` (>=50% realism pass rate or cut) | M2/M3 -> M5 (adv sets for Day 4) |
| **Gate 4** | End of Day 4 | All defended checkpoints (`rf_adv`, `ann_adv`, `cnn_adv`, `restricted_*`, `ensemble_hardened`) & realism audits frozen | M1/M5 -> M2 (Day 5 adaptive targets) |
| **Gate 5 (Code Freeze)** | Day 5 Noon / End | Adaptive attacks completed; `master_benchmark.py` tables & PNG plots exported and frozen | M5 -> All (Day 6 writing) |
| **Submission** | Day 7 Evening | Clean-clone check (`git lfs pull && pytest && python evaluation/master_benchmark.py --eval-only`) + 2 rehearsals | Final PDF, slides, repo |

---

## 3. Individual Member Timelines & Responsibilities

### Member 1 — Data, Baselines & Ensemble Lead
- **Owned Files:** [data_pipeline.py](../data/data_pipeline.py), `data/frozen_splits/`, [wrappers.py](../models/wrappers.py), `models/checkpoints/`, [defenses.py](../defenses/defenses.py) (`build_hardened_ensemble`), [feature_schema.json](../constraints/feature_schema.json) (jointly with M4), Report Section 1, Slide Assembly (jointly with M5).
- **Timeline:**
  - **Day 1 (Hours 0–6):** Set up `.venv` via `uv`, configure Git LFS, ingest CIC-IDS2017 CSVs into `data/raw/`, strip whitespace, drop `Destination Port`, `Fwd Header Length.1`, and zero-variance columns; freeze ordered feature list with M4 and push `X_sample.npy` (2,000 rows) + `y_sample.npy` by **Hour 6**.
  - **Day 1 (Hours 6–12):** Verify `pytest tests/test_shapes.py` passes on `X_sample.npy`; scaffold `models/wrappers.py` (`RF`, `ANN`, `1D-CNN`, `SoftVotingEnsemble`).
  - **Day 2:** Execute leakage-free session-grouped splits (`train_main` 56%, `train_shadow` 14%, `val` 15%, `test` 15%, `X_test_mal_1k.npy`); fit median imputer + `StandardScaler` strictly on `X_train_main`; train & freeze `rf_baseline`, `ann_baseline`, `cnn_baseline` wrapped in ART estimators (**Gate 2**).
  - **Day 3:** Compute clean baseline metrics (Macro-F1, Attack Recall, FPR, ROC-AUC, per-family breakdown) and build baseline soft-voting ensemble.
  - **Day 4:** Combine M5's defended RF, ANN, and CNN checkpoints into `ensemble_hardened` (**Gate 4**).
  - **Day 5:** Expose differentiable ANN+CNN sub-ensemble surrogate for M2's adaptive PGD run; support final code freeze (**Gate 5**).
  - **Day 6:** Draft **Report Section 1** (Splitting, Leakage Prevention & Clean Baselines), make 2–3 slides, and co-compile final PDF & deck with M5.
  - **Day 7:** Run clean-clone reproducibility check and timed rehearsals.
- **Fail-Safe Cutoff:** If 1D-CNN tuning lags on Day 2, freeze a compact 2-block 1D-CNN and prioritize ensemble probability calibration.

### Member 2 — White-Box & Adaptive Attack Lead
- **Owned Files:** [whitebox_attacks.py](../attacks/whitebox_attacks.py), `attacks/generated_adv/`, Report Section 2.
- **Timeline:**
  - **Day 1 (Hours 0–6):** Initialize `.venv` via `uv` and verify ART white-box attack imports (`FastGradientMethod`, `BasicIterativeMethod`, `ProjectedGradientDescent`, `DeepFool`).
  - **Day 1 (Hours 6–12):** Build `whitebox_attacks.py` skeletons and smoke-test against M1's `X_sample.npy` (**Gate 1**).
  - **Day 2:** Wire M4's 4-step semantic projector (`domain_constraints.py`, delivered End of Day 2) into FGSM, PGD, and DeepFool wrappers.
  - **Day 3:** Execute **Unconstrained** and **M4-Projected** FGSM, PGD ($\epsilon \in \{0.05, 0.10, 0.20\}$), and DeepFool (on `X_test_mal_1k.npy`) against `ann_baseline` and `cnn_baseline`. Export `.npy` adversarial sets by **Day 3 Evening** to unblock M5's Day 4 inoculation training.
  - **Day 4:** Package baseline attack `.npy` sets and finalize adaptive attack script targeting defended checkpoints.
  - **Day 5 (Morning, Hours 96–108):** Regenerate constrained white-box PGD attacks **directly against defended checkpoints** (`ann_adv`, `cnn_adv`, `restricted_ann`, `restricted_cnn`, and differentiable ANN+CNN surrogate of `ensemble_hardened`) before **Gate 5 (Day 5 Noon)**.
  - **Day 6:** Draft **Report Section 2** (Unconstrained, Constrained & Adaptive White-Box Evasion) + 2–3 slides.
  - **Day 7:** Participate in clean-clone check and rehearsals.
- **Fail-Safe Cutoff:** Run `DeepFool` strictly on `X_test_mal_1k.npy`; drop `BIM` if `PGD-20` already captures iterative gradient behavior.

### Member 3 — Black-Box & IDSGAN Lead
- **Owned Files:** [blackbox_attacks.py](../attacks/blackbox_attacks.py), `attacks/generated_adv/`, Report Section 3.
- **Timeline:**
  - **Day 1 (Hours 0–6):** Initialize `.venv` via `uv` and confirm GPU environment (Colab T4 / CUDA) for WGAN and ZOO workloads.
  - **Day 1 (Hours 6–12):** Scaffold PyTorch surrogate MLP, ART `ZooAttack`, and PyTorch `IDSGAN` (WGAN) against `X_sample.npy` (**Gate 1**).
  - **Day 2:** Train shadow surrogate MLP strictly on M1's disjoint `X_train_shadow` split (14%); launch IDSGAN WGAN training on full `X_train_main` malicious flows (GPU).
  - **Day 3:** Run surrogate transfer attacks (full `X_test`), query-limited `ZooAttack` (`X_test_mal_1k.npy`) against all baselines, and IDSGAN realism/evasion check on `X_val` (**Gate 3: IDSGAN Go/No-Go**).
  - **Day 4:** Export surrogate & black-box adversarial `.npy` sets (feeding M5's Day 4 offline RF augmentation) and prepare adaptive black-box evaluations against defended models.
  - **Day 5:** Deliver black-box transfer/query evaluation sets against defended checkpoints before **Gate 5**.
  - **Day 6:** Draft **Report Section 3** (Black-Box Surrogate Transfer, ZOO & IDSGAN Evasion) + 2–3 slides.
  - **Day 7:** Participate in clean-clone check and rehearsals.
- **Fail-Safe Cutoff (Hard End-of-Day-3 Go/No-Go):** If IDSGAN exhibits mode collapse or `< 50%` realism pass rate on `X_val`, freeze Surrogate Transfer + Constrained ZOO as final black-box deliverables.

### Member 4 — Domain-Constraint & Realism Lead
- **Owned Files:** [feature_schema.json](../constraints/feature_schema.json), [domain_constraints.py](../constraints/domain_constraints.py), [realism_auditor.py](../constraints/realism_auditor.py), Report Section 4.
- **Timeline:**
  - **Day 1 (Hours 0–6):** Partner with M1 to audit CIC-IDS2017 columns and freeze the exact ordered feature list in `feature_schema.json` by **Hour 6**.
  - **Day 1 (Hours 6–12):** Classify every frozen feature into `immutable`, `mutable_integer`, `mutable_continuous`, or `derived_rate`, and record physical bounds (`Gate 1`).
  - **Day 2:** Implement 4-step semantic projection in `domain_constraints.py` (inverse-transform -> clamp/round -> recompute derived rates -> re-scale) and functional checks in `realism_auditor.py`; deliver to M2, M3, M5 by **End of Day 2 (Gate 2)**.
  - **Day 3:** Audit M2's unconstrained vs. projected adversarial sets and build the **Scaled-to-Raw Epsilon Translation Table**.
  - **Day 4:** Complete realism and functional-consistency audits across all M2 and M3 baseline attack `.npy` sets (**Gate 4**).
  - **Day 5:** Audit Day 5 adaptive attack outputs and export finalized realism summary tables before **Gate 5**.
  - **Day 6:** Draft **Report Section 4** (Functional Dependencies, Semantic Projection & Attack Unrealism Audit) + 2–3 slides.
  - **Day 7:** Participate in clean-clone check and rehearsals.
- **Fail-Safe Cutoff:** If full-feature invariant definitions lag, enforce the top-25 core CICFlowMeter functional invariants (byte/packet/duration ratios + non-negativity).

### Member 5 — Inoculation, Restricted Defense & Benchmark Lead
- **Owned Files:** [test_shapes.py](../tests/test_shapes.py), [defenses.py](../defenses/defenses.py), `defenses/hardened_models/`, [master_benchmark.py](../evaluation/master_benchmark.py), `evaluation/results/`, Report Section 5 & Synthesis, Slide Assembly (jointly with M1).
- **Timeline:**
  - **Day 1 (Hours 0–6):** Initialize `.venv` via `uv` and verify CI merge-gate workflow.
  - **Day 1 (Hours 6–12):** Extend `tests/test_shapes.py` against `X_sample.npy` (**Gate 1**) and verify `defenses.py` & `master_benchmark.py` interfaces.
  - **Day 2:** Finalize `master_benchmark.py` enforcing $\mathcal{M}_{\text{TP}}$-only ASR, Macro-F1, Recall, FPR, ROC-AUC, and per-attack-family metrics (**Gate 2**).
  - **Day 3:** Dry-run benchmark scripts on clean baselines and verify GPU capacity for Day 4 adversarial training.
  - **Day 4:** Train **Adversarially Inoculated ANN & CNN** (ART `AdversarialTrainer` + M4-projected PGD), **Offline-Augmented RF** (`X_train_main` + M2 constrained PGD + M3 surrogate samples), and **Restricted-Feature RF, ANN, CNN**; freeze checkpoints (**Gate 4**).
  - **Day 5 (Afternoon, Hours 108–120):** Execute `master_benchmark.py` across all `(Model x Defense x Attack Type)` combinations (clean, non-adaptive transfer, adaptive white-box) and export finalized CSV tables & PNG plots (**Gate 5**).
  - **Day 6:** Draft **Report Section 5 & Master Comparison**, create 2–3 slides, and co-compile final PDF & deck with M1.
  - **Day 7:** Lead clean-clone verification (`git lfs pull && pytest && python evaluation/master_benchmark.py --eval-only`) and coordinate timed rehearsals.
- **Fail-Safe Cutoff:** Use fast FGSM or PGD-5 inside `AdversarialTrainer` if PGD-20 adversarial training exceeds 45 minutes on GPU.
