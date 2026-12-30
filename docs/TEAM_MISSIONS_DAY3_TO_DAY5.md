# Team Lead Missions — Day 3 to Day 5 Execution Plan

**Project:** Adversarial Attacks Against ML-Based IDS (`CIC-IDS2017`)
**Repo:** `https://github.com/kacem101/Adversial_Attacks_Against_Ml_Based_Ids`
**Current `main` Status:** `fcd85fb` (plus **PR #8** `m4/day3-realism-audit`)
**Updated:** 2026-12-30

---

## Live Status Snapshot

| Member | Track | Current Status | Immediate Blocker? |
| :--- | :--- | :--- | :---: |
| **M1 (`M071m2d`)** | Data, Baselines & Ensemble | **Done through Gate 2** — frozen splits (`56/14/15/15`), `scaler.joblib`, `imputer.joblib`, `rf/ann/cnn_baseline`, `models/wrappers.py`, `build_hardened_ensemble`, `baseline_clean_metrics.json`, `docs/MEMBER1_REPORT.md` | Waiting on M5 (`rf_adv`/`ann_adv`/`cnn_adv`) for `ensemble_hardened` |
| **M2 (`moussakh189`)** | White-Box & Adaptive Attacks | **Done through Day 3** — PR #1, PR #5, PR #6 merged (`28` real adversarial `.npy` files + `4` `*_tp_idx.npy` files in `attacks/generated_adv/`) | Ready for Day-5 adaptive once M5/M1 freeze defended models |
| **M3** | Black-Box, ZOO & IDSGAN | **NOT STARTED** — `attacks/blackbox_attacks.py` still stub | **#1 CRITICAL-PATH BLOCKER** |
| **M4 (`kacem101`)** | Domain Constraints & Realism | **Done through Day 3** — PR #2, PR #3 merged; **PR #8** audits all `28` M2 files + exports tables/plots + `docs/MEMBER4_REPORT.md` | Ready to audit M3 (Day 4) & M2 adaptive (Day 5) |
| **M5 (`priofallsyns`)** | Defenses & Master Benchmark | **Code merged (PR #7)** — `defenses/defenses.py`, `evaluation/master_benchmark.py`, tests. **No defended checkpoints or benchmark CSVs yet.** | 3 small bugs to fix before running benchmark & Day-4 training |

---

## Mission Briefs (Copy-Paste Ready)

### 1. Member 3 — Black-Box, ZOO & IDSGAN *(URGENT — #1 Critical Path)*
Everything you need is already live on `main`: `X_train_shadow.npy` (`361,530 × 68`), `X_train_main.npy`, `X_val.npy`, `X_test.npy`, `X_test_mal_1k.npy`, `rf/ann/cnn_baseline`, `scaler.joblib`, `constraints/domain_constraints.py`, and `constraints/realism_auditor.py`.

**Tasks:**
1. Implement `attacks/blackbox_attacks.py`:
   - `train_shadow_surrogate`: train local PyTorch MLP **strictly on `X_train_shadow.npy` / `y_train_shadow.npy`** (never touch `X_test` or `X_train_main`).
   - **Surrogate Transfer attacks:** craft attacks on the shadow surrogate and export full-test TP adversarial arrays targeting `rf_baseline`, `ann_baseline`, and `cnn_baseline` (both unconstrained and M4-projected using `make_domain_projector()`).
   - **Query-limited `ZooAttack`:** run strictly on **`X_test_mal_1k.npy`** (`1,000` rows — GPU/Colab recommended).
   - **`IDSGAN` (WGAN):** train on **`X_train_main` malicious flows** (GPU/Colab T4) and run the **Gate-3 Go/No-Go check on `X_val` using `constraints.realism_auditor.audit_realism`**. If mode collapse or `< 50%` realism pass rate, **freeze Surrogate Transfer + Constrained ZOO** as final black-box deliverables.
2. **Required filename convention** (so M4's `audit_attacks.py` and M5's `master_benchmark.py` align automatically):
   - `<model>_<surrogate|zoo|idsgan>[_eps<val>]_<unconstrained|constrained>.npy`
   - Plus `{model}_test_tp_idx.npy` (full-test attacks) and `{model}_mal1k_tp_idx.npy` (`zoo` / `1k` attacks).
3. Push Day-3/4 outputs so **M5** can train offline-augmented `rf_adv` and **M4** can run Day-4 realism audits.
4. Draft `docs/MEMBER3_REPORT.md` (Report Section 3) + 2–3 slides once Day-5 adaptive black-box runs freeze.

---

### 2. Member 5 (`priofallsyns`) — Defenses & Master Benchmark
Great PR #7! Before running Day-4 defense training and `evaluation/master_benchmark.py` against real `.npy` files, fix **3 concrete bugs/gaps**:

1. **Fix `DeepFool` / `mal1k` alignment bug in `evaluation/master_benchmark.py`:**
   - `_evaluate_adversarial_sets()` checks `if "mal1k" in stem.lower():`, but M2's DeepFool files are named `ann_baseline_deepfool_*.npy` / `cnn_baseline_deepfool_*.npy` (no `"mal1k"` substring). Currently it aligns `984`/`944` rows against full `X_test` TP (`~59k`) and raises `ValueError`.
   - **Fix:** Treat `any(k in stem.lower() for k in ("mal1k", "deepfool", "zoo"))` as `test_mal_1k` (or load `{model}_mal1k_tp_idx.npy` / `{model}_test_tp_idx.npy` directly, matching `constraints/audit_attacks.py`).
2. **Fix `_load_model_bundle()` in `evaluation/master_benchmark.py`:**
   - Add `ensemble_baseline` (`SoftVotingEnsemble` over `rf/ann/cnn_baseline`).
   - Support loading `RestrictedFeatureClassifier` checkpoints (right now `*_restricted.pt` is loaded into bare `TabularANN`/`TabularCNN` without the feature mask wrapper!).
3. **Day-4 defense training (`defenses/defenses.py` → `defenses/hardened_models/`):**
   - `train_restricted_feature_model` currently hardcodes `device="cpu"` and an unweighted loss loop — align with M1's **balanced class-weighted CrossEntropy** (and optional CUDA) so minority families (`Brute Force`, `Web/Botnet`) don't collapse.
   - `train_adversarial_nn` (`ann_adv`, `cnn_adv`): pass `attack_cfg={"projector": make_domain_projector(), ...}`. Use FGSM or PGD-5 if PGD-20 exceeds 45 min on GPU.
   - **Zero test leakage:** NEVER pass `X_test` or M2's `attacks/generated_adv/*_test*` files into `train_augmented_rf`! Craft a **training-only** adversarial subset from `X_train_main` (+ M3 shadow surrogate samples once ready).
   - Export frozen checkpoints: `rf_adv.joblib`, `ann_adv.pt`, `cnn_adv.pt`, `rf_restricted.joblib`, `ann_restricted.pt`, `cnn_restricted.pt`.
4. **Day 5 (Gate 5):** Run `python evaluation/master_benchmark.py --eval-only` across all `(Model × Defense × Attack Type)` combinations separating **Non-Adaptive Transfer ASR** from **Adaptive White-Box ASR**, freeze CSVs & PNGs, and draft Report Section 5.

---

### 3. Member 2 (`moussakh189`) — White-Box Cleanup & Day-5 Adaptive Attacks
Awesome Day-3 delivery (PR #6)! All 28 files passed M4's audit (`100.0%` constrained realism vs `0.0–1.1%` unconstrained).

**Tasks:**
1. **Quick cleanup:** Remove the duplicate `modes = []` block in `attacks/whitebox_attacks.py` (lines 263–282).
2. **Coordinate on the Day-3 cascade discovery before Day-5 Adaptive PGD:**
   - M4's audit found that naive post-hoc Step-3 rate recomputation clips short flows to `Flow Duration = 0 → 1 µs`, blowing `Flow Bytes/s` up to **`2.071 GB/s` (`+77.84σ`, `1,556×` the nominal `ε = 0.05` budget)** — causing `ann_baseline` `FGSM ε=0.05` constrained ASR (**`52.2%`**) to exceed unconstrained ASR (**`26.0%`**)!
   - For **Day-5 adaptive attacks** against `ann_adv`, `cnn_adv`, `ann_restricted`, `cnn_restricted`, and M1's `DifferentiableSubEnsemble(ann_adv, cnn_adv)`:
     - Keep post-hoc projection for apples-to-apples comparison **plus** discuss/add an **in-loop projected PGD** (or `L∞`-bounded / floor-preserving variant) so Report Section 2 & 4 report both fairly.
     - Save outputs using the `_adaptive` mode tag (`<model>_pgd_eps<val>_adaptive.npy` + `*_tp_idx.npy`) so M4/M5 keep **Non-Adaptive Transfer** and **Adaptive White-Box** separate.
3. Draft `docs/MEMBER2_REPORT.md` (Report Section 2) + 2–3 slides.

---

### 4. Member 1 (`M071m2d`) — Report Polish & Hardened Ensemble
Great baseline delivery in `0f4f3ba`!

**Tasks:**
1. **Report Section 1 (`docs/MEMBER1_REPORT.md`):** Add 1 sentence documenting the unclipped negative CICFlowMeter overflow rows retained in `train_main` (`Fwd Header Length` min `-9.66e9` → `scaler.mean_ = -19,100`, `scale_ = 11.26 MB`, leaving `25` ANN / `23` CNN pre-existing negative rows in clean `X_test` TP — matches `docs/MEMBER4_REPORT.md` Section 4.1).
2. **Day 4 (`ensemble_hardened`):** Once M5 pushes `rf_adv`, `ann_adv`, `cnn_adv`, assemble `build_hardened_ensemble(...)` and expose **`DifferentiableSubEnsemble(ann_adv, cnn_adv)`** for M2's Day-5 adaptive PGD run.
3. **Day 6–7:** Co-compile the unified PDF report and 12–15 slide deck with Member 5; run the clean-clone reproducibility check (`git lfs pull && pytest && python evaluation/master_benchmark.py --eval-only`).

---

### 5. Member 4 (`kacem101`) — Day 4–7 Follow-Through
1. Once **M3** pushes black-box/IDSGAN `.npy` sets (Day 4) and **M2** pushes `_adaptive` `.npy` sets (Day 5), re-run:
   ```powershell
   .venv\Scripts\python.exe -m constraints.audit_attacks
   ```
   to regenerate `m4_realism_audit_summary.csv`, `m4_epsilon_translation_table.csv`, `m4_realism_audit_report.json`, and both PNG charts.
2. Update `docs/MEMBER4_REPORT.md` with M3 (surrogate/ZOO/IDSGAN) and Day-5 adaptive audit tables + 2–3 presentation slides.
3. Participate in Day-7 clean-clone verification and timed rehearsals.

---

## Gate Schedule Check
- **Gate 3 (End of Day 3 — M3 Go/No-Go):** Pending M3 (`IDSGAN` vs. cut to Surrogate + ZOO).
- **Gate 4 (End of Day 4 — Defended Models & Audits):** Pending M5 (`*_adv`, `*_restricted`), M1 (`ensemble_hardened`), M3 exports, and M4 Day-4 re-audit.
- **Gate 5 (Day 5 Freeze):** Pending M2 adaptive attacks, M4 adaptive audit, and M5 `master_benchmark.py --eval-only` tables/plots.
