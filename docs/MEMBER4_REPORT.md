# Report Section 4 — Functional Dependencies, Semantic Projection & Attack Unrealism Audit

**Owner:** Member 4 (Domain-Constraint & Realism Lead)  
**Modules:** [feature_schema.json](../constraints/feature_schema.json), [schema_audit.py](../constraints/schema_audit.py), [domain_constraints.py](../constraints/domain_constraints.py), [realism_auditor.py](../constraints/realism_auditor.py), [audit_attacks.py](../constraints/audit_attacks.py)  
**Artifacts:** [m4_realism_audit_summary.csv](../evaluation/results/m4_realism_audit_summary.csv) (`77` rows: `64` attack files + `13` clean baselines), [m4_epsilon_translation_table.csv](../evaluation/results/m4_epsilon_translation_table.csv) (`960` rows), [m4_realism_audit_report.json](../evaluation/results/m4_realism_audit_report.json), [m4_realism_pass_rates.png](../evaluation/results/m4_realism_pass_rates.png), [m4_epsilon_raw_deltas.png](../evaluation/results/m4_epsilon_raw_deltas.png), [m4_day5_adaptive_inloop_audit.png](../evaluation/results/m4_day5_adaptive_inloop_audit.png)

---

## 4.1 Raw CIC-IDS2017 Audit & Protocol Constraints

Streaming audit (`schema_audit.py`) across all `2,830,743` non-empty flows in both `TrafficLabelling/` (`85` cols, `1.12 GB`) and `MachineLearningCVE/` (`79` cols, `0.82 GB`) established the exact frozen feature contract (`feature_schema.json`, `v1.0.0`, `frozen: true`, `68` ordered features):

- **Dropped (16 + `Label`):** 6 session/ID columns (`Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Protocol`, `Timestamp`), leaky `Destination Port`, exact duplicate `Fwd Header Length.1` (`0` mismatches across `2,830,743` rows), and 8 zero-variance columns (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd/Bwd Avg * Bulk *`).
- **Four disjoint semantic categories:** `immutable` (`24`: 10 TCP flags, 3 TCP window/header-min fields, 11 server-side backward stats), `mutable_integer` (`18`), `mutable_continuous` (`11`), and `derived_rate` (`15`).
- **Protocol sentinels vs. CICFlowMeter bugs:** `Init_Win_bytes_forward = -1` (`1,001,189` rows) and `Init_Win_bytes_backward = -1` (`1,441,552` rows) are valid non-TCP/no-SYN-ACK sentinels (`[-1, 65535]`) and are preserved. By contrast, negative `Flow Duration` (`115` rows, min `-13`), `Flow IAT Min` (`2,891`), `Fwd Header Length` (`35`, min `-3.22e10`), `Bwd Header Length` (`22`, min `-1.07e9`), and `min_seg_size_forward` (`35`, min `-5.37e8`) are CICFlowMeter timestamp/32-bit-overflow artifacts.
- **Unclipped overflow skew caveat:** Because those artifact rows remained in `train_main` when `scaler.joblib` was fit (Option B, Issue #4), `Fwd Header Length` exhibits `scaler.mean_ = -19,100` and `scale_ = 11.26 MB`, and clean `X_test` TP rows show `baseline_orig_violating_rows = 25` (`ann_baseline`, `n=59,182`) and `23` (`cnn_baseline`, `n=56,873`).
- **Verified CICFlowMeter formulas:** All 4 rate columns scale by `Flow Duration / 1e6` (microseconds; packet-rate max rel err `≤ 5.89e-8` across `2,827,761` rows). `Average Packet Size == Packet Length Mean * (N + 1) / N` (`< 1e-8` rel err across all 8 files; naive `total_bytes / total_pkts` differs by `7–11` bytes on average due to CICFlowMeter's first-packet double-count quirk).

## 4.2 Four-Step Semantic Projection & `float32`-Aware Realism Auditing

`project_adversarial_examples(X_adv_scaled, X_orig_scaled, scaler, schema)` enforces domain validity in four steps:
1. **Unscale:** Inverse-transform `X_adv_scaled` and `X_orig_scaled` in `float64` (preventing division amplification).
2. **Repair:** Restore all `24` immutable columns verbatim from raw `X_orig` (preserving `-1` sentinels), clip mutable columns to `feature_bounds`, and round `18` `mutable_integer` columns.
3. **Recompute:** Deterministically recompute all `15` `derived_rate` features (`dur_sec = max(Flow Duration, 1.0) / 1e6`, `Total Backward Packets == 0 → 0.0`, integer-rounded inputs inside ratio/floor formulas) and clip to bounds.
4. **Rescale:** Re-apply frozen `StandardScaler`, copy exact scaled `immutable` columns from `X_orig_scaled`, verify finiteness, and cast to `float32`.

`audit_realism(...)` evaluates finiteness, non-negativity, physical bounds, immutability, integer integrality, derived-rate consistency, and `-1` sentinel preservation using per-element `float32`-aware tolerances (`max(tol, 2 * eps_f32 * max(|x_scaled|, 1) * scale_)`). On `Flow Duration` (`scale_ = 3.51e7` µs), sub-ULP `float32` quantization shifts a clean `9 µs` flow to `7.95 µs`, which would otherwise trigger false `12.5%` rate failures on clean data.

## 4.3 Day-3 Audit Results: Unconstrained vs. Constrained White-Box Attacks

All `28` adversarial `.npy` files exported by Member 2 (PR #6) plus `4` clean TP baselines were audited (`evaluation/results/m4_realism_audit_summary.csv`):

| Model | Attack (`n_TP`) | Uncon. ASR | Uncon. Realism | Con. ASR | Con. Realism | Uncon. med `L∞` | Con. med / p95 `L∞` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ann_baseline` | FGSM `ε=0.05` (`59,182`) | `26.0%` | `1.1%` | `52.2%` | **`100.0%`** | `0.05σ` | `8.48σ` / `77.83σ` |
| `ann_baseline` | FGSM `ε=0.10` (`59,182`) | `38.9%` | `1.1%` | `48.6%` | **`100.0%`** | `0.10σ` | `8.48σ` / `77.83σ` |
| `ann_baseline` | FGSM `ε=0.20` (`59,182`) | `65.3%` | `1.1%` | `48.3%` | **`100.0%`** | `0.20σ` | `13.92σ` / `77.84σ` |
| `ann_baseline` | PGD `ε=0.05` (`59,182`) | `33.3%` | `0.0%` | `36.7%` | **`100.0%`** | `0.05σ` | `8.48σ` / `77.83σ` |
| `ann_baseline` | PGD `ε=0.10` (`59,182`) | `50.2%` | `0.0%` | `32.7%` | **`100.0%`** | `0.10σ` | `8.48σ` / `77.83σ` |
| `ann_baseline` | PGD `ε=0.20` (`59,182`) | `77.6%` | `0.0%` | `35.2%` | **`100.0%`** | `0.20σ` | `13.96σ` / `77.83σ` |
| `ann_baseline` | DeepFool (`984`) | `99.5%` | `0.0%` | `25.8%` | **`100.0%`** | `0.28σ` | `9.94σ` / `77.83σ` |
| `cnn_baseline` | FGSM `ε=0.05` (`56,873`) | `42.5%` | `0.0%` | `29.9%` | **`100.0%`** | `0.05σ` | `1.41σ` / `77.83σ` |
| `cnn_baseline` | FGSM `ε=0.10` (`56,873`) | `79.5%` | `0.0%` | `37.8%` | **`100.0%`** | `0.10σ` | `1.41σ` / `77.84σ` |
| `cnn_baseline` | FGSM `ε=0.20` (`56,873`) | `98.8%` | `0.0%` | `37.5%` | **`100.0%`** | `0.20σ` | `19.84σ` / `77.84σ` |
| `cnn_baseline` | PGD `ε=0.05` (`56,873`) | `42.7%` | `0.0%` | `30.4%` | **`100.0%`** | `0.05σ` | `8.48σ` / `77.83σ` |
| `cnn_baseline` | PGD `ε=0.10` (`56,873`) | `79.9%` | `0.0%` | `38.2%` | **`100.0%`** | `0.10σ` | `9.36σ` / `77.84σ` |
| `cnn_baseline` | PGD `ε=0.20` (`56,873`) | `99.9%` | `0.0%` | `30.3%` | **`100.0%`** | `0.20σ` | `19.78σ` / `77.84σ` |
| `cnn_baseline` | DeepFool (`944`) | `99.3%` | `0.0%` | `22.8%` | **`100.0%`** | `0.17σ` | `1.41σ` / `77.84σ` |

- **Clean baseline audit:** `95.5%` (`ann_baseline`, `test`: `59,182` rows, `25` pre-existing negative artifact rows) and `95.4%` (`cnn_baseline`, `test`: `56,873` rows, `23` artifact rows); residual `4.5%` reflects tiny-duration `float32` rate drift and unclipped raw artifacts.
- **Why unconstrained attacks fail reality:** `0.0%` pass rate on 11/14 files (`1.1%` on `ann_baseline` FGSM), simultaneously violating `15/15` derived formulas, `9` integer counts, `22–23` immutable fields (max raw drift up to `21.56M` on `ann_baseline` DeepFool and `6.00M` on PGD `ε=0.20`), and breaking `Init_Win_bytes_backward = -1` on `9,276` ANN / `7,867` CNN flows (`~84–88%` sentinel preservation).
- **Constrained robustness drop:** Restoring immutables and functional consistency collapses `DeepFool` ASR (`99.5% → 25.8%` ANN, `99.3% → 22.8%` CNN) and `1D-CNN` `PGD ε=0.20` ASR (`99.9% → 30.3%`). *(Note: Unconstrained `DeepFool` varies by `0.3 pp` across CPU/GPU float32 evals — `99.19%` M2/M5 vs `99.49%` M4 on ANN; `99.15%` M2 / `99.26%` M4 / `99.58%` M5 on CNN, i.e., 3–4 boundary rows. Constrained `DeepFool` matches identically to 6 decimals: `0.258130` ANN / `0.227754` CNN.)*

## 4.4 Scaled-to-Raw Epsilon Translation & Nonlinear Cascade Discovery

Full per-feature table exported in `evaluation/results/m4_epsilon_translation_table.csv` (`960` rows across all `64` attack files). Selected values for `ann_baseline` constrained PGD:

| Feature (unit) | `ε = 0.05` (med `|Δ|` / theory) | `ε = 0.10` (med `|Δ|` / theory) | `ε = 0.20` (med `|Δ|` / theory) |
| :--- | :---: | :---: | :---: |
| `Flow Duration` (ms) | `1,754.1` / `1,754.1` | `3,508.2` / `3,508.2` | `4,911.5` / `7,016.5` |
| `Total Length of Fwd Packets` (B) | `630.0` / `630.4` | `1,261.0` / `1,260.7` | `2,521.0` / `2,521.5` |
| `Fwd Packet Length Max` (B) | `39.0` / `39.0` | `78.0` / `78.0` | `156.0` / `156.1` |
| `Packet Length Mean` (B) | `16.0` / `16.0` | `32.0` / `32.0` | `63.9` / `63.9` |
| `Total Fwd Packets` (count) | `5.0` / `37.6` | `5.0` / `75.1` | `4.0` / `150.2` |
| `Fwd Header Length` (B) | `100.0` / `563,191.3` | `100.0` / `1,126,382.5` | `100.0` / `2,252,765.1` |

> **Key Scientific Finding — Nonlinear Rate-Cascade Amplification:**  
> Even at `ε = 0.05`, subtracting `0.05 × 35.1 s = 1.75 s` drives short flows negative, clipping `Flow Duration` to `0 µs` (divisor floored to `1 µs`). Dividing payload bytes by `1e-6 s` explodes `Flow Bytes/s` up to `2.071 GB/s` (**`+77.84σ`**, **1,556× the nominal `ε = 0.05` budget**!). Similarly, clipping `Total Fwd Packets` to `1` jumps `Down/Up Ratio` by up to `+70.6σ` and `Fwd Packet Length Mean` by `+27.8σ`. This explains why `ann_baseline` `FGSM ε=0.05` constrained ASR (**`52.2%`**) exceeds unconstrained ASR (**`26.0%`**) — a concrete empirical demonstration of the nonlinear cascade effects warned about in the NIDS literature.

## 4.5 Day-4 & Day-5 Audits: Black-Box (M3) & Adaptive White-Box (M2)

All `6` Member 3 sidecar sets (`idsgan`, `surrogate_transfer`, `zoo_{rf,ann,cnn,ensemble}`) and all `30` Member 2 Day-5 adaptive/in-loop PGD-20 sets (`ann_adv`, `cnn_adv`, `ann_restricted`, `cnn_restricted`, `ensemble_hardened`) were audited with exact `0.0` immutable drift across every single file.

### 4.5.1 Member 3 Black-Box & Generative Audit (`blackbox_constrained`)

| Attack File | Split (`n`) | Overall Pass | Derived Pass | Immut. Drift | Med / p95 / Max `L∞` (`σ`) | Target ASR (TP-only) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `idsgan.npy` | `val` (`61,619`) | **`100.0%`** | `100.0%` | `0.0` | `7.51 / 77.84 / 77.84` | *(see M3 Table 3.5)* |
| `surrogate_transfer.npy` | `test` (`60,090`) | **`100.0%`** | `100.0%` | `0.0` | `7.65 / 77.83 / 117.24` | *(see M3 Table 3.3)* |
| `zoo_rf.npy` | `mal1k` (`1,000`) | **`100.0%`** | `100.0%` | `0.0` | `1.19e-7 / 0.006 / 25.78` | `0.40%` |
| `zoo_ann.npy` | `mal1k` (`1,000`) | `99.9%` | `99.9%` | `0.0` | `1.19e-7 / 0.008 / 25.78` | `0.71%` |
| `zoo_cnn.npy` | `mal1k` (`1,000`) | `99.9%` | `99.9%` | `0.0` | `1.19e-7 / 0.006 / 25.78` | `0.11%` |
| `zoo_ensemble.npy` | `mal1k` (`1,000`) | `99.9%` | `99.9%` | `0.0` | `1.19e-7 / 0.007 / 25.78` | `0.70%` |

- **Root cause of `99.9%` on `zoo_{ann,cnn,ensemble}` (1/1,000 row):** Row `650` has `orig_dur_us = raw_dur_us = 32.94693 µs` (float32-quantized `32 µs` flow). Recomputing integer `32 µs` rates yields `62,500.0` pkt/s versus `60,606.06` pkt/s from the float32-decoded duration (`rel = 0.031250034 = 1/32`). This is a pure `float32` quantization artifact on a `32 µs` flow, not an attack bug.
- **Note on `idsgan.npy` split origin:** `idsgan.npy` originates from **`X_val`** (`61,619` malicious rows), kept strictly separate from `X_test` in both `audit_attacks.py` (`subset=val`) and `master_benchmark.py` (`subset=val_malicious`, `scenario=blackbox_val`).

### 4.5.2 Member 2 Day-5 Adaptive PGD-20 Audit (Finalized PR #19/#20 Checkpoints)

Every one of the `30` regenerated Day-5 adaptive files achieves **`100.0%` overall realism pass rate**, **`100.0%` derived-rate consistency**, and **`0.0` immutable drift** (`m4_day5_adaptive_inloop_audit.png`), matching Member 5's `master_asr_adaptive.csv` to 4 decimal places:

| Defended Target (`n_rows`) | `ε` | Post-Hoc ASR | In-Loop ASR | Post-Hoc med / p95 `L∞` | In-Loop med / p95 `L∞` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ann_adv` (`58,690`) | `0.05` | `2.85%` | `3.47%` | `1.41 / 77.83σ` | `1.41 / 77.83σ` |
| `ann_adv` (`58,690`) | `0.10` | `2.85%` | `5.35%` | `6.23 / 77.84σ` | `1.41 / 77.84σ` |
| `ann_adv` (`58,690`) | `0.20` | `5.30%` | **`10.65%`** | `12.54 / 77.84σ` | `3.68 / 77.84σ` |
| `cnn_adv` (`57,148`) | `0.05` | `3.78%` | `4.71%` | `8.48 / 77.83σ` | `8.48 / 77.83σ` |
| `cnn_adv` (`57,148`) | `0.10` | `7.44%` | `6.49%` | `9.89 / 77.84σ` | `9.89 / 77.84σ` |
| `cnn_adv` (`57,148`) | `0.20` | `21.55%` | `21.09%` | `16.92 / 77.84σ` | `19.82 / 77.84σ` |
| `ann_restricted` (`59,184`) | `0.05–0.20` | `0.00%` | `0.00%` | `1.42–5.21 / 77.82–77.83σ` | `1.19e-7 / 0.006σ` |
| `cnn_restricted` (`57,951`) | `0.05–0.20` | `0.00%` | `0.00%` | `1.51–5.65 / 77.82–77.83σ` | `1.19e-7 / 0.006σ` |
| **`ensemble_hardened` (true 3-model soft-vote, `58,753` aligned)** | `0.05` | `2.53%` | `2.73%` | `8.48 / 77.83σ` | `7.06 / 77.83σ` |
| **`ensemble_hardened` (true 3-model soft-vote, `58,753` aligned)** | `0.10` | `2.17%` | `1.85%` | `8.79 / 77.84σ` | `8.48 / 77.84σ` |
| **`ensemble_hardened` (true 3-model soft-vote, `58,753` aligned)** | `0.20` | `4.41%` | **`8.02%`** | `14.54 / 77.84σ` | `19.83 / 77.84σ` |

- **True 3-model ensemble vs. 2-model surrogate:** Against M2's `DifferentiableSubEnsemble(ann_adv, cnn_adv)` surrogate, `ε=0.20` reached `10.58%` (post-hoc) and `11.11%` (in-loop). Evaluating the **same** attacks on the true 3-model `ensemble_hardened` (`rf_adv + ann_adv + cnn_adv`, `58,701` clean TP inside the `58,753` aligned rows) drops ASR to **`4.41%`** (post-hoc) and **`8.02%`** (in-loop), demonstrating the protective benefit of heterogeneous model diversity.
- **Why in-loop `p95 L∞` still reaches `77.84σ`:** Although `run_inloop_projected_pgd` clips intermediate steps to `X_orig ± ε`, its final step calls `projector(X_cur, X_orig)` without post-clipping derived rates (`attacks/whitebox_attacks.py:362-363`). Short flows clamped to `1 µs` therefore still exhibit the `2.071 GB/s` (`~77.8σ`) rate cascade — while maintaining `100.0%` formula consistency.
- **Why `ann_restricted`/`cnn_restricted` show `77.8σ` (post-hoc) vs `0.006σ` (in-loop):** Both achieve `0.00%` ASR because all `24` kept features are immutable (`0` attacker degrees of freedom). Post-hoc PGD uses `num_random_init=1` on unused mutable columns (which projection clamps into rate spikes), whereas in-loop PGD uses `num_random_init=0` and receives zero gradient, leaving flows nearly unchanged (except `max = 25.78σ` repairing a pre-existing negative-artifact clean flow).

## 4.6 Limitations

- **Necessary, not sufficient:** `100.0%` pass rate proves semantic and formula consistency with CICFlowMeter, *not* full packet-level PCAP replayability (TCP checksums, MTU limits, exploit survival).
- **Pre-existing raw artifacts:** Unclipped negative `Fwd Header Length` overflow rows remain in `train_main` / `X_test` (`max = 25.78σ` even on untouched `zoo_*` and restricted in-loop runs where projection repairs a clean artifact row).
- **Reproducible audit CLI:** `.venv\Scripts\python.exe -m constraints.audit_attacks` regenerates all `77` summary rows, `960` epsilon rows, JSON report, and all `3` PNG figures end-to-end.
