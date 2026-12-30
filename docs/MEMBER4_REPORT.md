# Report Section 4 — Functional Dependencies, Semantic Projection & Attack Unrealism Audit

**Owner:** Member 4 (Domain-Constraint & Realism Lead)  
**Modules:** [feature_schema.json](../constraints/feature_schema.json), [schema_audit.py](../constraints/schema_audit.py), [domain_constraints.py](../constraints/domain_constraints.py), [realism_auditor.py](../constraints/realism_auditor.py), [audit_attacks.py](../constraints/audit_attacks.py)  
**Artifacts:** [m4_realism_audit_summary.csv](../evaluation/results/m4_realism_audit_summary.csv), [m4_epsilon_translation_table.csv](../evaluation/results/m4_epsilon_translation_table.csv), [m4_realism_audit_report.json](../evaluation/results/m4_realism_audit_report.json), [m4_realism_pass_rates.png](../evaluation/results/m4_realism_pass_rates.png), [m4_epsilon_raw_deltas.png](../evaluation/results/m4_epsilon_raw_deltas.png)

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
- **Constrained robustness drop:** Restoring immutables and functional consistency collapses `DeepFool` ASR (`99.5% → 25.8%` ANN, `99.3% → 22.8%` CNN) and `1D-CNN` `PGD ε=0.20` ASR (`99.9% → 30.3%`).

## 4.4 Scaled-to-Raw Epsilon Translation & Nonlinear Cascade Discovery

Full per-feature table exported in `evaluation/results/m4_epsilon_translation_table.csv` (`420` rows). Selected values for `ann_baseline` constrained PGD:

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

## 4.5 Limitations & Day-4/5 Audit Readiness

- **Necessary, not sufficient:** `100.0%` pass rate proves semantic and formula consistency with CICFlowMeter, *not* full packet-level PCAP replayability (TCP checksums, MTU limits, exploit survival).
- **Post-hoc vs. in-loop projection:** Day-3 attacks apply projection once after PGD generation; Day-5 adaptive evaluations should explicitly document whether projection runs post-hoc or per step, and whether derived recomputation is L∞-budgeted.
- **Reusable Day-4/5 CLI:** Running `.venv\Scripts\python.exe -m constraints.audit_attacks` automatically picks up Member 3's black-box/IDSGAN `.npy` sets (Day 4) and Member 2's adaptive `.npy` sets (Day 5) with zero code changes.
