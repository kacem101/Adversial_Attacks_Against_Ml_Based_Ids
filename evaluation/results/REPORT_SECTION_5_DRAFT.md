# Section 5 (Draft) — Inoculation, Restricted-Feature Defense, and Master Benchmark (Member 5)

**Status:** Draft from real frozen-test evaluation + real restricted/adv checkpoints trained on `X_train_main`. Adversarial training/inoculation done with fast fallback config (PGD-5, 3 epochs). RF augmentation is **partial** (train-only M2 constrained PGD samples; no M3 surrogate samples yet). No adaptive attacks.

## 5.1 Scope and metric discipline
- Evaluation uses frozen `X_test` / `y_test` only (no test data used for training).
- ASR is **TP-only**: denominator = malicious samples correctly detected before attack (`y_true==1 and y_pred_clean==1`); numerator = those that become benign after attack.
- Clean metrics: Accuracy, Macro-F1, Attack Recall (Detection Rate), FPR, ROC-AUC, confusion counts.
- Per-attack-family breakdown: `evaluation/results/master_family_metrics.csv`.
- Scenarios separated: `non_adaptive` (native baseline-target attacks), `non_adaptive_transfer` (baseline ANN/CNN attack sets evaluated on other target models), `adaptive` (separate CSV; none yet).  
  - Transfer uses source model TP-index alignment (`*_test_tp_idx.npy` / `*_mal1k_tp_idx.npy`) but computes ASR over the **target model's own correctly detected samples**.

## 5.2 Clean results (real, frozen test split, n=388,186)
Source: `evaluation/results/master_clean_metrics.csv`

| Model | Accuracy | Macro-F1 | Attack Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| RF baseline | 0.998854 | 0.997811 | 0.997138 | 0.000832 | 0.999963 |
| ANN baseline | 0.978433 | 0.960527 | 0.984889 | 0.022749 | 0.998361 |
| CNN baseline | 0.941726 | 0.899386 | 0.946464 | 0.059141 | 0.988832 |
| Ensemble baseline (RF+ANN+CNN, soft-vote) | 0.982730 | 0.968269 | 0.993709 | 0.019281 | 0.999631 |
| **RF adv (partial)** | 0.998843 | 0.997791 | 0.996905 | 0.000802 | 0.999962 |
| **ANN adv (PGD-5 inoculation)** | 0.979281 | 0.959799 | 0.914561 | 0.008866 | 0.996644 |
| **CNN adv (PGD-5 inoculation)** | 0.931909 | 0.842037 | 0.573739 | 0.002493 | 0.977667 |
| **RF restricted** | 0.991836 | 0.984708 | 0.998336 | 0.009354 | 0.999278 |
| **ANN restricted** | 0.923815 | 0.876421 | 0.983658 | 0.087145 | 0.987875 |
| **CNN restricted** | 0.898417 | 0.841582 | 0.967216 | 0.114183 | 0.980725 |
| **Ensemble hardened (RF_adv+ANN_adv+CNN_adv)** | 0.989327 | 0.979058 | 0.933666 | 0.000479 | 0.999738 |

Observation (clean): RF_adv stays near RF baseline. ANN_adv/CNN_adv (fast PGD-5 inoculation) reduce FPR sharply but also reduce attack recall (CNN_adv severe). Restricted models preserve recall but increase FPR. Hardened ensemble lowers FPR substantially but loses recall vs baseline ensemble.

## 5.3 Native non-adaptive white-box attacks (real, M2 baseline-targeted; TP-only ASR)
Source: `evaluation/results/master_asr_tp_only.csv` (`scenario=non_adaptive`, `evaluation_mode=native`, ALL-family rows).

Mean native ASR (ALL-family across available M2 attacks):
- ANN baseline (source=ANN): **0.4786**
- CNN baseline (source=CNN): **0.5498**

(Per-attack details remain in CSV; see prior draft for representative FGSM/PGD/DeepFool rows.)

### Why ANN FGSM ε=0.05 constrained (52.2%) > unconstrained (26.0%) (M4 evidence)
Per `docs/MEMBER4_REPORT.md` (Member 4): M4 projection clips invalid values (e.g., `Flow Duration` < 0 -> 0 µs, packet counts floored to 1) then recomputes derived/rate features. This creates nonlinear cascades (e.g., `Flow Bytes/s` up to +77.84σ, ~1556× nominal ε budget; amplified `Down/Up Ratio` / `Fwd Packet Length Mean`), making the domain-repaired sample more evasive while 100% domain-valid. Empirical NIDS-specific cascade effect (not a benchmark bug).

## 5.4 Non-adaptive transfer evaluation (real, M2 baseline attack sets reused)
Source: `evaluation/results/master_asr_transfer.csv` (ALL-family mean ASR by target/source).

| Target model | Source = ANN baseline | Source = CNN baseline |
|---|---:|---:|
| ANN baseline | (native) 0.4786 | 0.1380 |
| CNN baseline | 0.1952 | (native) 0.5498 |
| RF baseline | 0.7034 | 0.6961 |
| Ensemble baseline | 0.4048 | 0.4707 |
| ANN restricted | 0.1917 | 0.0431 |
| CNN restricted | 0.1661 | 0.1172 |
| RF restricted | 0.4967 | 0.4989 |
| ANN adv (PGD-5) | 0.2257 | 0.0555 |
| CNN adv (PGD-5) | 0.1021 | 0.1375 |
| RF adv (partial) | 0.3927 | 0.4809 |
| Ensemble hardened | 0.2383 | 0.1559 |

Observation (transfer): restricted/adv models generally reduce transfer ASR vs their baselines in this non-adaptive transfer setting (especially CNN_adv/ANN_adv vs same-architecture baselines), but RF_adv is still highly vulnerable to ANN/CNN-sourced transfer and RF baselines show high transfer ASR. This is **not** adaptive robustness; M2 adaptive attacks against defended models are still required.

## 5.5 Training details (real, train-only)

- **Restricted models (RF/ANN/CNN):** trained on `X_train_main` only (1,433,391 rows). Dropped 44 features = `mutable_integer` (18) + `mutable_continuous` (11) + `derived_rate` (15); kept 24 immutable flags/backward/window features. Mask = zero dropped columns (shape preserved). ANN/CNN restricted used balanced class-weighted loss and CUDA; **3 epochs** (hardcoded in current M5 function) — **note: M1 baselines used 12 epochs with val-selected best checkpoint** (epoch mismatch; see §5.6).
- **ANN_adv / CNN_adv:** ART `AdversarialTrainer` + M4-projected PGD (EvasionAttack proxy applies `project_adversarial_examples` after each PGD generate). Train-only on full `X_train_main`. Config: `eps=0.1`, `eps_step=0.03`, `max_iter=5` (PGD-5, 45-min fallback rule), `nb_epochs=3`, `batch_size=512`, `ratio=0.5`, projector=`make_domain_projector()` (M4). Saved `ann_adv.pt`, `cnn_adv.pt`.
- **RF_adv (PARTIAL):** trained on `X_train_main` + 30,000 train-only malicious adversarial samples crafted by M2 `run_whitebox_attack` (PGD, eps=0.1, constrained with M4 projector) against ANN baseline source; malicious rows sampled across 14 attack families from `X_train_main` only. **No M3 surrogate/black-box samples included yet** (M3 blocker). Saved `rf_adv.joblib`.

## 5.6 Missing / blocked / caveats
- **Restricted ANN/CNN epoch mismatch:** M1 baselines used 12 epochs (best-val selection). Current restricted ANN/CNN checkpoints were trained with 3 epochs. Need confirmation before retraining (would overwrite `ann_restricted.pt` / `cnn_restricted.pt`).
- **RF_adv partial:** missing M3 surrogate/black-box adversarial training samples.
- **Adaptive attacks:** none (`master_asr_adaptive.csv` empty) — needs M2 adaptive reruns against defended models.
- **M3 black-box attacks:** none in `attacks/generated_adv/`.
- **No test-data training:** all training/crafting above used `data/frozen_splits/*train_main*` only.

## 5.7 Reproducibility (Member 5)
- Eval only: `.venv\Scripts\python.exe evaluation\master_benchmark.py --eval-only`
- Tests: `.venv\Scripts\python.exe -m pytest tests/ -v` (25 passed)
- Training scripts used (temp, train-only): restricted/adv/rf_adv scripts under local temp; checkpoints saved to `defenses/hardened_models/`.
