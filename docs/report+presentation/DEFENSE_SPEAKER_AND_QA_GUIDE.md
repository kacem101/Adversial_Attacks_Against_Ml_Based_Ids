# Realism Before Robustness — 5-Speaker Defense Script, Q&A Guide & Day-Of Checklist

**Institution:** National School of Cybersecurity (NSCS) — *École Nationale Supérieure en Cybersécurité* (`enscs.edu.dz`)  
**Course:** Advanced Network Architecture  |  **Supervisor:** Dr. Meghzili  |  **Date:** December 2026  
**Presentation:** `NSCS_ML_IDS_Presentation.pdf` (**19 slides**)  |  **Report:** `NSCS_ML_IDS_Final_Report.pdf` (**13 pages**)  
**Desk Handout:** `NSCS_Jury_Reference_Sheet.pdf` (**1 page A4, print 1 copy per juror**)  
**Live Demo:** `.venv\Scripts\python.exe scripts\demo_defense.py` (offline, read-only, `<2 s`)

---

## 1. Speaker Allocation & Timing Budgets

Target finishing **1–2 minutes under** your limit to absorb transitions cleanly.

| Block | Slides | Speaker | Focus | 12-min Slot | 15-min Slot |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **A. Opening & Hook** | `01–03` | **Belkacem Medjitna** (M4, Q&A router) | Problem, 3-color visual grammar, Row #24 concrete hook | `2:00` | `2:30` |
| **B. Data & Schema** | `04–08` | **Fehis Mohamed Essadek** (M1) + **Belkacem** (Slide 08) | Pipeline, deduplication, 11-model clean table, clean ablation, f32-aware vs. strict `1e-3` audit | `2:45` | `3:30` |
| **C. White-Box Evasion** | `09–11` | **Khenfri Moussa** (M2) | Unconstrained vs. projected ASR (`+26.2` to `−76.8 pp`), ε-curves, clamping artifact | `2:15` | `2:45` |
| **D. Black-Box & Transfer** | `12–14` | **Baghdouche Yacer** (M3) | Split-isolated surrogate / ZOO / IDSGAN (`X_val`), dual-scale teal/crimson heatmap | `1:45` | `2:15` |
| **E. Defenses & Synthesis** | `15–19` | **Abdelhak Sellah** (M5) | Adaptive PGD (unclipped `77.84σ`), minority CIs, limitations, **60 s CLI demo**, closing | `2:30` | `3:00` |
| **Buffer** | — | — | Handoffs + `demo_defense.py --mode row` (run after Slide 03 or Slide 19) | `0:45` | `1:00` |
| **Total** | `19` | **5 speakers** | **Complete defense** | **`12:00`** | **`15:00`** |

*(Tip: if your slot is **≤10 min**, let Belkacem take `01–03` + `08` quickly and trigger only `--mode row --row 24`—skip `--mode audit` unless asked in Q&A.)*

---

## 2. Slide-by-Slide Speaking Cues & Handoff Lines

### Block A — Belkacem Medjitna (Slides `01–03`)
- **Slide 01 (Title):** State the title (*Realism Before Robustness*), team, Dr. Meghzili, and one-line thesis: *"Before claiming an ML intrusion detector is broken or robust, you must audit whether the attack obeys network-flow equations."*
- **Slide 02 (Visual Grammar):** Spend **20 seconds** teaching the 3 colors once: *"Hatched crimson means invalid, error, or overshoot. Emerald means formula-consistent. Slate-teal means valid attack success or clean recall. We never mix those meanings."* Briefly point to Q1–Q3.
- **Slide 03 (One Real Flow — Row #24):** Point physically across the row: clean `DDoS` flow (`110,745 µs`, `p_mal = 1.000`) → unconstrained FGSM (`−1.64M µs`, `−34.6 pkts`, **still caught**) → projected (`0 µs → 2.07 GB/s`, **`p_mal = 0.393 EVADED`**). Mention that `project(X_test, X_test)` flips `0/59,182` ANN TPs.
  - **Handoff:** *"To show how we measured that without data leakage, Mohamed will walk through our dataset, baselines, and schema audit."*

### Block B — Fehis Mohamed Essadek (`04–07`) + Belkacem (`08`)
- **Slide 04 (Chapter 01):** Two-second pause so the audience resets.
- **Slide 05 (Pipeline):** Highlight `2,830,743 − 256,479 duplicates = 2,574,264 unique flows`, `block_size = 100`, scaler fit strictly on `X_train_main`, and note the local fix ensuring `MachineLearningCVE/` alone is ingested.
- **Slide 06 (Clean Chart) & Slide 07 (Clean Table):** Point straight at `rf_adv` (`0.9978` F1, `0.075%` FPR) vs. `ensemble_hardened` (`0.9850`, `0.71%`). Say honestly: *"Notice `rf_adv` beats the hardened ensemble on every clean metric—we keep the ensemble solely for neural diversity against untested tree attacks."*
- **Slide 08 (Consistency Breakdown — Belkacem):** Point at `0–1.1%` (`649` unchanged zero-gradient rows) vs. `100.0%` under float32-aware tolerance, **and proactively disclose** the `40.6%–81.7%` strict `1e-3` result (`4.95%` max `Flow Bytes/s` error from the `6.34 B/s` ULP floor) + the bottom bar (`2,636` failing clean ANN rows = `25` bounds + `2,611` rounding).
  - **Handoff:** *"With the audit boundaries clear, Moussa will show how projection changes white-box evasion."*

### Block C — Khenfri Moussa (Slides `09–11`)
- **Slide 09 (Chapter 02):** Reset beat.
- **Slide 10 (White-Box ASR):** Emphasize the **exact range `+26.19 pp` to `−76.80 pp`**—do *not* say "constraints always drop ASR." Point to the three ANN rises (`↑26.2`, `↑9.6`, `↑3.4`) and the CNN PGD-20 `ε = 0.20` (`↓69.6`) + DeepFool (`↓73.4 / ↓76.8`) drops.
- **Slide 11 (Epsilon Curves & Clamping Artifact):** Point at the dashed crimson curves climbing to `99–100%` while solid emerald curves flatten near `30–52%`. Read the pink banner calmly: *"That `2.071 GB/s` spike (`+77.84σ`, `1,556.7× ε = 0.05`) is a projector clamping artifact, not real network physics—and `Fwd Header Length` has `std = 11.26 MB`."*
  - **Handoff:** *"Next, Yacer moves from white-box gradients to black-box and cross-model transfer."*

### Block D — Baghdouche Yacer (Slides `12–14`)
- **Slide 12 (Chapter 03):** Reset beat.
- **Slide 13 (Black-Box Table):** Stress **split isolation**—IDSGAN (`61,619` malicious `X_val` rows) is never pooled with `X_test`. Highlight ZOO `< 0.72%`, surrogate `0.00%` on `rf_adv`, and IDSGAN **`2 / 61,275 (<0.01%)`** on `rf_adv`.
- **Slide 14 (Dual-Scale Transfer Matrix):** Contrast the **teal left block** (valid ASR) with the **crimson right block** (invalid unconstrained ASR). Point at the boxed **`RF adv` row**: `0.2% / 1.0%` valid transfer vs. **`70.7% / 94.0%`** invalid transfer!
  - **Handoff:** *"Finally, Abdelhak will cover our defenses, adaptive PGD evaluation, and minority-family costs."*

### Block E — Abdelhak Sellah (Slides `15–19` + 60 s Live Demo)
- **Slide 15 (Chapter 04):** Reset beat.
- **Slide 16 (Adaptive PGD-20):** Explain **why the left panel is teal, not green** (attack wins are worse for the defender), call out `ann_adv` `2.849%` (`1,672`) vs `2.854%` (`1,675`), disclose **`Ens. hard. n_TP = 58,753`** (2-model subensemble attacked, not `59,341`), and point at the right panel: **crimson bars hit `77.84σ` (`389×–1,557×`)** because the final projection is unclipped.
- **Slide 17 (Family Recall — Ochre to Teal):** Highlight that DoS/DDoS/PortScan = `91.6%` of malicious test rows. Call out **`FTP-Patator` `98.3% → 68.3% [65.4%, 71.1%]`**, **`Bot` `58.1% → 46.4% [40.5%, 52.4%]`**, `Infiltration 1/4 → 0/4 [0%, 49%]`, and **`SSH-Patator 86.0% [82.5%, 88.9%]`** adaptive in-loop ASR!
- **Slide 18 (Limitations & Recommendations):** Spend 20 s summarizing the 2–3 highest-impact lessons (no reading word-for-word).
- **Slide 19 (Four Core Findings + Demo):** Summarize in 4 bullets, **then switch to the pre-warmed terminal** and run:
  ```powershell
  .venv\Scripts\python.exe scripts\demo_defense.py --mode row --row 24
  ```
  (Optional 15 s follow-up if jury asks: `--mode audit --attack fgsm_005` or `--mode family --family "SSH-Patator"`.) Close with *"Thank you—we welcome your questions."*

---

## 3. Eight Hardest Jury Questions (≤30-Second Answers)

1. **“Why keep `ensemble_hardened` when `rf_adv` beats it on every reported metric?”** *(Route → Abdelhak / Mohamed)*
   > *"`rf_adv` does dominate every reported clean, transfer, surrogate, and IDSGAN metric—including 9.5× lower FPR (`0.075%` vs. `0.71%`). The only reason to evaluate `ensemble_hardened` is that we did not run adaptive non-differentiable attacks against `rf_adv`; keeping neural members tests a heterogeneous hedge, though we report honestly that its clean minority-class costs are steep."*

2. **“Your auditor claims `10⁻³` tolerance, yet `Flow Bytes/s` passes at `4.95%` error—isn't your `100%` misleading?”** *(Route → Belkacem)*
   > *"Yes, if stated without the floor—which is why v4 reports both. `StandardScaler` stored in `float32` quantizes `Flow Bytes/s` (`σ = 26.6M`) with a `2 · ε_f32 · σ = 6.34 B/s` floor, so low-rate flows can differ by up to `4.95%`. Under naive strict `1e-3`, sampled projected sets pass `40.6%–81.7%` (and clean `X_test` passes `49.6%`)."*

3. **“Why lock all 11 backward-direction features immutable while leaving `Fwd Header Length` mutable?”** *(Route → Belkacem)*
   > *"We treated server-generated backward statistics as attacker-uncontrolled to be conservative, and left `Fwd Header Length` mutable because TCP options can alter it. That is an honest asymmetry in the frozen schema: attackers can indirectly shift server replies, and `Fwd Header Length` has unclipped overflow rows (`σ = 11.26 MB`), allowing `±563 KB` shifts at `ε = 0.05`. Fixing both is our top schema-v2 priority."*

4. **“Couldn't the `+26.19 pp` jump on ANN FGSM `ε = 0.05` just come from projecting clean rounding errors?”** *(Route → Belkacem / Moussa)*
   > *"We ran the clean-projection ablation `project(X_test, X_test)`. It alters `3.49%` of rows (`13,542 / 388,186`), yet flips `0 / 59,182` (`0.000%`) ANN clean TPs and `0 / 59,712` ensemble TPs. So the `+26.19 pp` rise comes specifically from clamping perturbed flows—not clean re-quantization."*

5. **“Your `in-loop` PGD ends at `p95 = 77.84σ` (`389×–1,557× ε`)—isn't that an unfair attack?”** *(Route → Moussa)*
   > *"It is not a global `L∞`-bounded attack, which is why we renamed it `in-loop projected PGD`. Intermediate steps clip to `±ε`, but the final post-loop projection is unclipped to preserve formula consistency. A strict in-ball attack would clip or reject out-of-ball flows afterward—listed explicitly as a limitation."*

6. **“Why does Table 3 show `ensemble_hardened` `TP = 59,341` while Table 11 shows `n_TP = 58,753`?”** *(Route → Abdelhak / Moussa)*
   > *"Because adaptive gradient PGD cannot differentiate through Random Forest, the attack script crafted perturbations against the 2-model differentiable `ANN + CNN` subensemble (`58,753` TPs), then evaluated those samples against the full 3-model soft-voting ensemble (`59,341` TPs)."*

7. **“Why do unconstrained ANN FGSM sets score `1.10%` pass instead of `0.0%` at all three `ε`?”** *(Route → Moussa / Belkacem)*
   > *"All three share the exact same `649 / 59,182` rows (`1.0966%`) that are byte-for-byte unchanged (`|x_adv − x_orig| < 1e-9`) due to zero gradients on saturated inputs—and happen to pass the clean schema audit."*

8. **“Are your `100%` projected flows real network attacks you could replay with Scapy/tcpreplay?”** *(Route → Belkacem / Yacer)*
   > *"No. CSV formula consistency is necessary, not sufficient, for live PCAP replay. It does not check TCP checksums, MTU framing, congestion timing, or exploit payload survival—so we intentionally avoid calling them 'packet-valid' or 'realistic.'"*

---

## 4. Extra Demo-Day Checklist (10 Minutes Before)

- [ ] Print **1 copy per juror** of `NSCS_Jury_Reference_Sheet.pdf` (A4 color, fit-to-page, no scaling distortion).
- [ ] Copy `NSCS_ML_IDS_Presentation.pdf`, `NSCS_ML_IDS_Final_Report.pdf`, `NSCS_Jury_Reference_Sheet.pdf`, and `DEMO_FALLBACK_TRANSCRIPT.txt` to a **USB backup**.
- [ ] Test **full-screen PDF** (`Ctrl+L` in Adobe / `F11` in Edge) on the **actual projector**; dim front ceiling lights if possible so Deep Pine `#0E281E` stays crisp.
- [ ] Pre-open 3 windows: (1) Presentation PDF on Slide 01, (2) Report PDF parked at Table 5 / Appendix A for Q&A, (3) Terminal in repo root with `.venv` active—run `demo_defense.py --mode row --row 24` once to warm PyTorch/joblib caches.
- [ ] Enable **Do Not Disturb**, plug in laptop charger, bring HDMI/USB-C adapter, and name one teammate to advance slides if you don't have a clicker.
- [ ] **GitHub check:** Decide whether to commit the 3 local patches (`data_pipeline.py`, `whitebox_attacks.py`, `REPORT_SECTION_5_DRAFT.md`), `scripts/demo_defense.py`, and the updated `README.md` before presenting—if you keep them uncommitted, note it if a juror opens GitHub live.
