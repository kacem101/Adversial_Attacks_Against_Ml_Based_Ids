# Member 4 Setup, Raw CSV Audit Summary & Hour-6 Handoff Runbook

**Owner:** Member 4 (Domain-Constraint & Realism Lead)  
**Branch:** `m4/day1-schema-scaffolding`  
**Owned Modules:** [feature_schema.json](../constraints/feature_schema.json), [schema_audit.py](../constraints/schema_audit.py), [domain_constraints.py](../constraints/domain_constraints.py), [realism_auditor.py](../constraints/realism_auditor.py), [test_constraints.py](../tests/test_constraints.py)

---

## 1. Environment & Repository Verification

1. **Python `.venv` & Dependency Check (`uv`):**
   - Python `3.10.10` in `.venv/`
   - `uv pip check --python .venv\Scripts\python.exe` passes with all 38 installed packages compatible (`numpy>=1.26.0,<2.0.0`, `pandas`, `scikit-learn`, `torch`, `adversarial-robustness-toolbox`, `pytest`).
2. **Git & Git LFS Hygiene:**
   - `git lfs version` (`git-lfs/3.7.0`) active; `.gitattributes` tracks `*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.joblib`, `*.pkl`.
   - `data/raw/*` and `*.csv` outside `evaluation/results/` remain gitignored; never commit raw CIC-IDS2017 CSVs.
3. **Baseline Gate:**
   - Run `pytest tests/test_shapes.py -v` and `pytest tests/test_constraints.py -v` before committing or opening a PR to `main`.

---

## 2. Staged CIC-IDS2017 Raw CSV Audit Findings

Audited via streaming chunk execution (`python -m constraints.schema_audit audit --raw-dir data/raw`):

### 2.1 Directory Comparison (`TrafficLabelling/` vs. `MachineLearningCVE/`)

| Property | `data/raw/GeneratedLabelledFlows/TrafficLabelling/` | `data/raw/MachineLearningCSV/MachineLearningCVE/` |
| :--- | :--- | :--- |
| **Files** | 8 daily/period CSVs | 8 daily/period CSVs |
| **Columns** | **85** (includes 6 session-key cols + 79 ML cols; 70 whitespace-padded) | **79** (`Destination Port` + 77 numeric cols + `Label`; 65 whitespace-padded) |
| **Raw Rows** | `3,119,345` | `2,830,743` |
| **All-NaN Trailing Rows** | `288,602` (all in `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`) | `0` |
| **Non-Empty Rows** | **`2,830,743`** | **`2,830,743`** |
| **Non-UTF-8 Files** | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` (`cp1252`, en-dash `\x96` in `Web Attack – *`) | None (`utf-8` with U+FFFD replacement chars in `Web Attack` labels) |

- **Recommendation for Member 1:** Ingest `GeneratedLabelledFlows/TrafficLabelling/` with encoding fallback `("utf-8", "cp1252", "latin1")` and `dropna(how="all")` so intra-day session-grouped splitting has `Source IP`, `Destination IP`, and `Timestamp`. Dropping `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Protocol`, `Timestamp`, `Destination Port`, `Fwd Header Length.1`, and the 8 zero-variance columns reduces **both** directories to the exact same **68** feature columns.

### 2.2 Verified Schema & Data-Quality Anomalies (All `2,830,743` Non-Empty Rows)

1. **Exact 8 Zero-Variance Columns (`min == max == 0.0`):**
   - `Bwd PSH Flags`, `Bwd URG Flags`
   - `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`
   - `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`
2. **Exact Duplicate Column:**
   - `Fwd Header Length` vs. `Fwd Header Length.1` has **`0` mismatches** across all `2,830,743` rows.
3. **`NaN` and `Inf` Rows (Zero-Duration Division):**
   - `Flow Bytes/s`: `1,358` `NaN`, `1,509` `Inf`
   - `Flow Packets/s`: `0` `NaN`, `2,867` `Inf`
   - Exact alignment with `2,867` rows where `Flow Duration == 0` (`1,358 + 1,509 == 2,867`).
4. **Negative Protocol Sentinels (Valid — Preserve in Bounds):**
   - `Init_Win_bytes_forward = -1`: `1,001,189` rows (UDP / non-TCP flows; valid domain `[-1, 65535]`)
   - `Init_Win_bytes_backward = -1`: `1,441,552` rows (non-TCP or unidirectional TCP without backward SYN-ACK; valid domain `[-1, 65535]`)
5. **CICFlowMeter Negative Artifacts (Invalid Physical Values):**
   - Timestamp jitter / negative duration (`115` rows `Flow Duration < 0`, min `-13.0`; propagates to `Flow Bytes/s`, `Flow Packets/s`, `Flow IAT Mean`, `Flow IAT Max`, and `2,891` rows `Flow IAT Min < 0`, `17` rows `Fwd IAT Min < 0`).
   - Signed 32-bit integer overflow in header totals (`35` rows `Fwd Header Length` min `-32,212,234,632`; `22` rows `Bwd Header Length` min `-1,073,741,320`; `35` rows `min_seg_size_forward` min `-536,870,661`).
   - Physical domain bounds in [feature_schema.json](../constraints/feature_schema.json) enforce `min >= 0.0` (and `min >= 1.0` for `Total Fwd Packets` / `Subflow Fwd Packets`) while preserving `observed_min` and `-1` window sentinels.
6. **Microsecond `Flow Duration` Rate Scaling (`1e6`):**
   - Verified across all `2,827,761` finite positive-duration rows (`Flow Duration > 0`):
     - `Flow Packets/s = (Total Fwd Packets + Total Backward Packets) / (Flow Duration / 1e6)` — max rel error `2.95e-8`
     - `Fwd Packets/s = Total Fwd Packets / (Flow Duration / 1e6)` — max rel error `5.54e-8`
     - `Bwd Packets/s = Total Backward Packets / (Flow Duration / 1e6)` — max rel error `5.89e-8`
     - `Flow Bytes/s = (Total Length of Fwd Packets + Total Length of Bwd Packets) / (Flow Duration / 1e6)` — max rel error `4.95e-3` (due to scientific-notation float formatting in CIC-IDS2017 CSVs above `1e7` bytes).
   - Also verified: `Average Packet Size == Packet Length Mean * (Total Fwd Packets + Total Backward Packets + 1) / (Total Fwd Packets + Total Backward Packets)` (`< 1e-8` rel error), and `Down/Up Ratio == floor(Total Backward Packets / Total Fwd Packets)`.

---

## 3. Draft Feature Categorization (`68` Candidate Features)

In [feature_schema.json](../constraints/feature_schema.json) (`"frozen": false`, `"ordered_features": []` until Hour-6 sync with Member 1):

- **`immutable` (24):** 10 TCP flags (`Fwd PSH Flags`, `Fwd URG Flags`, `FIN..ECE Flag Count`), 3 TCP window/min-seg fields (`Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward`), and 11 server-side backward response stats (`Total Backward Packets`, `Total Length of Bwd Packets`, `Bwd Packet Length Max/Min/Std`, `Bwd IAT *`, `Bwd Header Length`).
- **`mutable_integer` (18):** Attacker-controllable integer timing, packet/byte counts, header length, packet size bounds, active/idle extremes (`Flow Duration`, `Total Fwd Packets`, `Total Length of Fwd Packets`, `Fwd Packet Length Max/Min`, `Flow IAT Max/Min`, `Fwd IAT Total/Max/Min`, `Fwd Header Length`, `Min/Max Packet Length`, `act_data_pkt_fwd`, `Active Max/Min`, `Idle Max/Min`).
- **`mutable_continuous` (11):** Continuous attacker-controllable summary stats (`Fwd Packet Length Std`, `Flow IAT Mean/Std`, `Fwd IAT Mean/Std`, `Packet Length Mean/Std`, `Active Mean/Std`, `Idle Mean/Std`).
- **`derived_rate` (15):** Deterministically recomputed in Step 3 (`Flow Bytes/s`, `Flow Packets/s`, `Fwd Packets/s`, `Bwd Packets/s`, `Fwd/Bwd Packet Length Mean`, `Avg Fwd/Bwd Segment Size`, `Average Packet Size`, `Packet Length Variance`, `Down/Up Ratio`, `Subflow Fwd/Bwd Packets`, `Subflow Fwd/Bwd Bytes`).

---

## 4. CLI Runbook

```powershell
# 1. Stream-audit raw CIC-IDS2017 CSVs (no full-dataset RAM blowup; cp1252 fallback enabled)
.venv\Scripts\python.exe -m constraints.schema_audit audit --raw-dir data\raw

# 2. Validate draft or frozen feature schema
.venv\Scripts\python.exe -m constraints.schema_audit validate --schema constraints\feature_schema.json

# 3. Hour-6 freeze once Member 1 exports ordered_features (JSON list or newline-delimited txt)
.venv\Scripts\python.exe -m constraints.schema_audit freeze --features-file <ordered_features.json> --version 1.0.0
.venv\Scripts\python.exe -m constraints.schema_audit validate --schema constraints\feature_schema.json --require-frozen

# 4. Run merge-gate and constraint tests
.venv\Scripts\pytest.exe tests/test_shapes.py -v
.venv\Scripts\pytest.exe tests/test_constraints.py -v
.venv\Scripts\pytest.exe -v
```

---

## 5. Hour-6 Member 1 Sync Checklist (Gate 1 Unblock)

Before freezing `constraints/feature_schema.json` at Hour 6:

- [ ] Confirm Member 1 reads `TrafficLabelling/` with `("utf-8", "cp1252", "latin1")` fallback, strips header whitespace, and calls `dropna(how="all")` (expected `2,830,743` clean rows).
- [ ] Confirm `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Timestamp`, and `Label` are used only for session grouping / labels and dropped before `X` matrix creation.
- [ ] Confirm whether `Protocol` is dropped (matching `MachineLearningCVE/`'s 68 shared features) or retained; if retained, add `Protocol` to `categories["immutable"]` and `feature_bounds` (`min=0, max=255`) before freezing.
- [ ] Confirm exact handling of the `2,867` `NaN`/`Inf` rows and `115`/`35` negative CICFlowMeter artifact rows (drop vs. clip/impute prior to `StandardScaler` fit, while keeping `-1` sentinels in `Init_Win_bytes_forward` / `Init_Win_bytes_backward`).
- [ ] Obtain Member 1's exact column-ordered `ordered_features` list matching `X_sample.npy` (`(2000, D)`).
- [ ] Run `python -m constraints.schema_audit freeze --features-file <m1_features.json>` and verify:
  - `python -m constraints.schema_audit validate --require-frozen` exits `0`
  - `pytest tests/test_shapes.py -v` and `pytest tests/test_constraints.py -v` pass with `X_sample.npy` (`D == len(ordered_features)`).

---

## 6. Day-2 Implementation Handoff (Pending Gate 2)

[domain_constraints.py](../constraints/domain_constraints.py) and [realism_auditor.py](../constraints/realism_auditor.py) remain Day-1 stubs raising `NotImplementedError` (their contract tests in [test_constraints.py](../tests/test_constraints.py) skip cleanly until Day 2):
- **Day 2 `domain_constraints.py`:** Implement 4-step `project_adversarial_examples(X_adv_scaled, X_orig_scaled, scaler, schema)`: inverse-scale -> restore `immutable`, clip `feature_bounds`, round `mutable_integer` -> recompute `derived_rate` formulas using microsecond `Flow Duration / 1e6` -> re-scale.
- **Day 2 `realism_auditor.py`:** Implement `audit_realism` (non-negativity, sentinel validity, integer integrality, immutability drift, and derived-rate consistency) and `compute_raw_unit_deltas` (median raw-unit $\Delta$ bytes, $\Delta$ packets, $\Delta$ ms table).
