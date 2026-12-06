# Adversarial Attacks Against ML-Based IDS: Technical Research Synthesis and 5-Person One-Week Execution Plan (v2)

Executing a cybersecurity project on **Adversarial Attacks against ML-based IDS** within a strict seven-day deadline requires bridging two distinct paradigms: the theoretical mechanics of adversarial machine learning (AML) and the operational constraints of network traffic engineering. While machine learning and deep learning models achieve clean detection accuracies ranging from 76.77% to 99.97% across standard network intrusion benchmarks, they remain vulnerable to calculated perturbations that force misclassification at inference time (evasion) or corrupt decision boundaries during training (poisoning). However, foundational cybersecurity research—including Apruzzese et al.’s *"Real Attackers Don't Compute Gradients"*—demonstrates that directly applying computer vision attacks (such as unconstrained Fast Gradient Sign Method or Projected Gradient Descent) to tabular network flow records often overstates real-world vulnerabilities by generating feature-space perturbations that cannot be replayed in real network environments. A rigorous project must therefore evaluate not only how adversarial algorithms degrade Intrusion Detection Systems (IDS), but whether those perturbations preserve the statistical and semantic relationships of network traffic and remain viable under realistic black-box constraints.

To complete both the research foundation and a scientifically valid experimental framework in **seven days**, the workload is partitioned into five balanced, interlocking tracks: **(1) Data Engineering, Baselines & Hardened Ensemble**, **(2) White-Box & Adaptive Gradient Attacks**, **(3) Black-Box Surrogate & Generative (IDSGAN) Attacks**, **(4) Domain-Constraint Projection & Problem-Space Realism Validation**, and **(5) Adversarial Inoculation, Restricted-Feature Defense & Master Benchmarking**. By Day 7, this division of labor produces a reproducible codebase, an auditable experimental testbed free of data leakage and evaluation bias, and a co-authored technical report comparing unconstrained feature-space evasion against semantically consistent, adaptive adversarial attacks and hardened defenses.

---

## Part 1: Research Foundation — Machine Learning-Based Intrusion Detection Systems (ML-NIDS)

### 1.1 Architectural Paradigms in ML-Based Intrusion Detection
Network Intrusion Detection Systems relying on machine learning (ML-NIDS) monitor host or network telemetry to classify traffic as benign or malicious. Rather than matching fixed signatures, ML-NIDS learn statistical decision boundaries within high-dimensional feature spaces. Across contemporary cybersecurity literature, target ML-NIDS architectures fall into three primary operational families.

First, classical tabular and tree-based ensembles—most notably Random Forests and multi-classifier ensembles—operate on aggregated traffic flow features to detect botnets, lateral movement (pivoting), and general intrusions. Second, Deep Neural Networks (DNNs) and sequential or spatial architectures—including standard Artificial Neural Networks (ANNs), Convolutional Neural Networks (CNNs), self-attention 1D-CNN-LSTM hybrids, and lightweight TinyLSTM models—are widely deployed across enterprise, IoT, and Software-Defined Networking (SDN-IoT) environments. Recent research on telemetry-aware runtime assurance reports that specialized on-device intrusion detection models achieve 2.7% higher accuracy than TinyLSTM at an 11% higher energy cost in accuracy-critical Cyber-Physical and Industrial IoT (CPS-IIoT) scenarios. Third, deep anomaly detectors and multi-classifier platforms—such as **Kitsune**, a state-of-the-art anomaly-based detector, and **Neptune**, an anomaly-based NIDS platform utilizing multiple machine learning classifiers and traffic flow features—model baseline network behavior to flag statistical deviations.

### 1.2 Benchmark Datasets and Operational Realities
Selecting appropriate datasets and splitting strategies is foundational to valid ML-NIDS evaluation. Empirical evaluations in the NIDS literature rely heavily on **CIC-IDS2017**, **CSE-CIC-IDS2018**, and **UNSW-NB15** for general network intrusion benchmarking, alongside **DReLAB** (*Deep Reinforcement Learning Adversarial Botnet*), a specialized benchmark dataset accompanied by code snippets and tutorials for evaluating adversarial evasion against botnet intrusion detection systems.

When establishing baseline models, your team must account for three documented empirical nuances regarding dataset quality, splitting leakage, and traffic non-stationarity:
* **Clean Accuracy Variance Across Benchmarks:** Evaluations across 16 benchmark datasets demonstrate that clean ML-NIDS classification accuracies vary substantially across environments (ranging from 76.77% to 99.97%). Analytical surveys caution that older benchmarks such as UNSW-NB15 suffer from outdated traffic patterns, making CIC-IDS2017, CSE-CIC-IDS2018, or DReLAB stronger primary choices.
* **Session Leakage in Random Splits:** In CIC-IDS2017, flows captured within the same attack session or capture day share highly correlated timing and packet-size signatures. A naive random row-level split leaks near-duplicate session flows across train and test sets, artificially inflating clean accuracy. Using a **day-based or session-grouped split** prevents this leakage (and if a stratified row split is used for class coverage, this inflation caveat must be explicitly reported).
* **Concept Drift:** Exploratory research by Apruzzese, Fass, and Pierazzi demonstrates that natural **concept drift** in network traffic interacts with adversarial perturbations, challenging classifier stability over time in operational ML-NIDS.

---

## Part 2: Adversarial Attacks Against ML-Based IDS — Taxonomy and the Realism Gap

### 2.1 Four-Pillar Taxonomy of Adversarial Attacks on NIDS
Adversarial attacks introduce calculated perturbations into training or query data to cause an ML-NIDS to fail in detecting malicious activity. Building on foundational AML taxonomies, recent analytical surveys categorize adversarial attacks against NIDS across four primary criteria:

| Taxonomy Dimension | Classification Categories | Technical Mechanism & Representative Algorithms | Operational Feasibility in NIDS Environments |
| :--- | :--- | :--- | :--- |
| **1. Attack Timing** | **Poisoning** (Training-time) vs. **Evasion** (Inference-time) | *Poisoning* injects manipulated data into the training set to corrupt the learning process. *Evasion* introduces perturbations into test-phase query samples to exploit learned decision boundaries at runtime. | Evasion is the primary focus of NIDS testing; inference-time threat models involve a wider array of attacker powers, making them potentially less disruptive than poisoning but much harder to prevent. |
| **2. Adversarial Goal** | **Targeted** vs. **Untargeted** | *Targeted* attacks force the model to misclassify an input into a specific incorrect class. *Untargeted* attacks force any incorrect classification without specifying the target class. | In binary NIDS (Benign vs. Attack), targeted and untargeted evasion converge on causing malicious traffic to be misclassified as Benign. |
| **3. Adversary Knowledge** | **White-Box**, **Grey-Box**, vs. **Black-Box** | *White-Box*: Full knowledge of architecture, training data, and parameters; uses gradient methods such as L-BFGS, FGSM, BIM, PGD, and DeepFool. *Grey-Box*: Partial knowledge of structure or behavior. *Black-Box*: No internal knowledge; uses iterative queries, surrogate models, GANs (IDSGAN), or Zeroth-Order Optimization (ZOO). | White-box access requires knowing proprietary, well-protected system internals. Grey-box and black-box transfer or generative attacks represent far more realistic threat models. |
| **4. Attack Frequency** | **One-Shot** vs. **Iterative** | *One-Shot* attacks generate adversarial perturbations in a single step. *Iterative* attacks update perturbations over multiple steps by repeatedly querying or evaluating the classifier. | Iterative attacks refine perturbations effectively in theory, but interactive query methods fail in practice if the attacker cannot observe feedback from the NIDS. |

### 2.2 The Core Research Dilemma: Feature Space vs. Problem Space
A central theoretical contribution of this project is quantifying the disconnect between **feature-space perturbations** and **problem-space manipulations**. Network intrusion detectors classify summarized tabular flow representations rather than raw packets. To model realistic capabilities, Apruzzese et al. define attacker **power** across five elements—including **Training Data** and **Manipulation Depth**, which distinguishes whether an adversary modifies live network traffic in the **problem space** or directly alters extracted variables in the **feature space**.

When standard white-box algorithms (FGSM, BIM, PGD, DeepFool) compute gradients to maximize classifier loss, they perturb features directly in scaled feature space. Unconstrained feature-space attacks suffer from three documented operational limitations:
1. **Attack Unrealism & Functional Dependencies:** Naive gradient steps modify immutable protocol fields, assign negative durations, leave integer packet counts fractional, or break deterministic formulas (such as `Flow Bytes/s = Total Bytes / Flow Duration`). Empirical evaluations establish that such perturbations cannot be replayed in real network environments. Conversely, feature-space attacks become significantly more plausible when enforced through **domain constraints and post-perturbation projection** that preserve statistical and functional relationships.
2. **Nonlinear Cascade Effects:** Recent IoT intrusion detection research shows that a minuscule change in the **problem space** (on the attacker's host) can trigger cascading changes across multiple dependent flow features.
3. **The Missing Oracle Constraint:** Operational NIDS consoles notify administrators exclusively through isolated management interfaces. Because an external attacker receives no live feedback on whether a packet evaded detection, query-intensive black-box attacks (like ZOO) require offline access to a replica or commercial NIDS, whereas surrogate transfer and generative models (IDSGAN) operate without target queries.

### 2.3 Advanced Black-Box and Generative Attack Frameworks
Because real adversaries rarely possess white-box gradients or live oracle access, offensive NIDS research emphasizes black-box surrogate models, generative adversarial networks (GANs), and reinforcement learning. In **IDSGAN**, a generative framework designed to evade black-box NIDS, the attacker pairs a Wasserstein GAN (WGAN) generator with a local **surrogate model** trained on shadow traffic to approximate the target detector's decision boundary, perturbing only mutable functional features while leaving immutable attack payloads intact. Furthermore, black-box studies highlight significant risks from **adversarial transferability**: adversarial examples crafted on a surrogate model frequently transfer across distinct target architectures, with empirical benchmarks indicating that CNN-based NIDS often exhibit different transfer sensitivity than ANN-based or tree-based models.

---

## Part 3: Defensive Countermeasures and Architecture Trade-Offs

Empirical evaluations of tabular NIDS defenses establish that **adversarial defense for tabular NIDS is validation-driven and dataset-specific**, rather than a universal silver bullet. Accordingly, your project evaluates three distinct defensive strategies alongside an explicit **adaptive attack** check:

1. **Adversarial Inoculation (Adversarial Training & Data Augmentation):** For differentiable neural models (ANN, CNN), ART's `AdversarialTrainer` iteratively injects constrained PGD samples into training batches. Because tree-based ensembles (Random Forest) lack gradients and are unsupported by ART's `AdversarialTrainer`, RF hardening requires **explicit offline augmentation**—retraining the RF on a combined dataset of clean flows plus constrained adversarial flows.
2. **Restricted-Feature Representation:** Dropping high-risk, easily manipulated flow features (such as inter-arrival time variances or padding-sensitive byte lengths) shrinks the attacker's perturbation surface, at the potential cost of reduced clean classification accuracy—a clean-vs.-robust trade-off that your experiments will directly measure.
3. **Heterogeneous Hardened Ensemble:** Combining a Random Forest, ANN, and CNN via soft-voting (`VotingClassifier`) introduces architectural diversity. Because the composite ensemble contains a non-differentiable Random Forest, evaluating it against white-box adversaries requires **adaptive surrogate/BPDA-style or black-box query attacks** rather than assuming naive gradient transfer alone proves robustness.

---

## Part 4: Revised 7-Day Execution Plan for a 5-Person Team

This revised 7-day execution plan resolves critical methodological, scheduling, and repository risks to ensure every result is scientifically defensible and reproducible:

### 4.0 Locked Experimental Protocol & Methodological Rules
1. **Task Formulation & Exact Metric Definitions:**
   * **Primary Evaluation Task:** **Binary Classification** (`0 = Benign`, `1 = Attack`) across all CIC-IDS2017 attack families, paired with a secondary **Per-Attack-Family Breakdown** (reporting evasion rates separately for DoS/DDoS, PortScan, Brute Force, and Web/Botnet flows so high-volume DoS flows do not mask minority-class failures).
   * **Attack Success Rate (ASR):** Computed **exclusively on true-positive malicious test samples** that the target model classified correctly prior to perturbation:
     $$	ext{ASR} = rac{\sum_{i \in \mathcal{M}_{	ext{TP}}} \mathbb{I}\!\left(f(x_i + \delta_i) = 	ext{Benign}ight)}{|\mathcal{M}_{	ext{TP}}|}$$
     where $\mathcal{M}_{	ext{TP}} = \{i : y_i = 	ext{Attack} \land f(x_i) = 	ext{Attack}\}$. Reporting ASR over all test rows (including already-missed attacks or benign traffic) is strictly prohibited.
   * **Clean Performance Metrics:** Macro-F1, Attack-Class Recall (Detection Rate), False Positive Rate (FPR), and ROC-AUC.
2. **Leakage-Free Data Splitting:**
   * Use a **day-based or session-grouped split** on CIC-IDS2017 (e.g., training on Tuesday/Wednesday/Thursday captures and testing on Friday captures, or grouping contiguous flow sessions) so near-duplicate flows from the same attack burst never appear in both train and test sets.
   * Carve the **Black-Box Surrogate Shadow Set (20% of the training split)** out of the training partition *by design* on Day 1 so Member 3's surrogate model never touches validation or test data.
3. **Adaptive Defense Evaluation:**
   * Evaluating hardened models solely on adversarial examples generated against *unhardened baselines* only measures **non-adaptive transfer robustness** and severely overstates defense strength. On Day 5, Member 2 must regenerate white-box constrained PGD attacks **directly against the defended ANN and CNN checkpoints** (and against the differentiable ANN+CNN sub-ensemble for the Hardened Ensemble), reporting **Non-Adaptive Transfer ASR** and **Adaptive White-Box ASR** in separate columns.
4. **Scaled-Space vs. Raw-Unit Perturbation Reporting:**
   * Because attacks run in `StandardScaler` space, Member 4's constraint module must inverse-transform perturbations to raw units to apply rounding (for integer packet counts), non-negativity clipping, and deterministic recalculation (`Flow Bytes/s`, `Flow Packets/s`), then re-scale back to standardized space. Every epsilon budget ($\epsilon \in \{0.05, 0.10, 0.20\}$) must also be reported in **raw physical units** (e.g., median $\Delta$ bytes, $\Delta$ packets, and $\Delta$ flow duration in milliseconds) so heavy-tailed feature distortions are transparent.
5. **Compute Budgets & Large-Artifact Storage:**
   * Slow iterative attacks (`ZooAttack` and `DeepFool`) run on a **fixed, stratified 1,000-sample malicious evaluation subset** (`X_test_mal_1k.npy`) using GPU acceleration (Google Colab T4 or local CUDA) for neural models.
   * Large `.npy` arrays and model checkpoints are tracked via **Git LFS** (or excluded from Git via `.gitignore` and synced via a deterministic download/build script) so `git clone` remains fast and clean on Day 7.

---

### 4.1 Balanced Role Assignments, Tooling & Fail-Safe Cutoffs

To prevent a Day 4/Day 5 bottleneck on Member 5, **Hardened Ensemble construction and baseline evaluation are assigned to Member 1**, balancing workload across all seven days.

| Role | Tech Stack | Primary Code & Data Deliverables | Report Ownership | Fail-Safe Cutoff |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1: Data, Baselines & Ensemble Lead** | `pandas`, `scikit-learn`, `torch`, `adversarial-robustness-toolbox` | `data_pipeline.py` (session/day split, train-only median imputer & `StandardScaler`, shadow slice carve-out), `rf_baseline`, `ann_baseline`, `cnn_baseline`, and `hardened_ensemble.py` (RF+ANN+CNN soft-voting) | **Section 1:** Session-Grouped Splitting, Leakage Prevention & Clean Baselines | If 1D-CNN tuning lags, freeze a compact 2-block 1D-CNN on Day 2 and focus on Ensemble calibration. |
| **Member 2: White-Box & Adaptive Attack Lead** | `ART` (`FastGradientMethod`, `BasicIterativeMethod`, `ProjectedGradientDescent`, `DeepFool`) | `whitebox_attacks.py` (unconstrained & M4-projected attacks on baselines + **adaptive attacks** regenerated against defended models on Day 5) | **Section 2:** Unconstrained, Constrained & Adaptive White-Box Evasion | Run DeepFool on the 1,000-sample subset (`X_test_mal_1k.npy`); drop BIM if PGD-20 covers iterative behavior. |
| **Member 3: Black-Box & IDSGAN Lead** | `ART` (`ZooAttack`), PyTorch surrogate MLP, `IDSGAN` (PyTorch WGAN) | `blackbox_attacks.py` (surrogate trained on M1's shadow split, query-limited ZOO on `X_test_mal_1k.npy`, and WGAN IDSGAN trained on the **full training split**) | **Section 3:** Black-Box Surrogate Transfer, ZOO & IDSGAN Evasion | **Hard Go/No-Go at End of Day 3:** If IDSGAN suffers mode collapse on full train split, lock Surrogate Transfer + ZOO. |
| **Member 4: Domain-Constraint & Realism Lead** | `numpy`, `pandas`, `scikit-learn` (inverse scaler) | `feature_schema.json` (**frozen Hour 6 Day 1**), `domain_constraints.py` (inverse-transform $ightarrow$ integer rounding $ightarrow$ rate recomputation $ightarrow$ re-scale), `realism_auditor.py`, raw-unit $\Delta$ table | **Section 4:** Functional Dependencies, Semantic Projection & Attack Unrealism Audit | Enforce top-25 core CICFlowMeter functional invariants (byte/packet/duration ratios + non-negativity). |
| **Member 5: Inoculation, Restricted Defense & Benchmark Lead** | `ART` (`AdversarialTrainer`), `scikit-learn`, `pytest`, `matplotlib` | `tests/test_shapes.py`, `defenses.py` (ART `AdversarialTrainer` for ANN/CNN, manual augmented retraining for RF, Restricted-Feature models), `master_benchmark.py` | **Section 5 & Synthesis:** Inoculation vs. Feature Restriction Trade-Offs & Master Tables | Use fast FGSM/PGD-5 inside `AdversarialTrainer` if PGD-20 adversarial training exceeds 45 minutes on GPU. |

---

### 4.2 Day-by-Day Execution Schedule (With Half-Day Buffer)

Every pull request into `main` must pass `pytest tests/test_shapes.py` (verifying array shapes, absence of `NaN`/`Inf`, and scaler bounds).

#### Day 1: Schema Freeze, Leakage-Free Splits & Hour-6 Unblock
* **Hours 0–6 (All Members):** Initialize Git repository with **Git LFS** configured for `*.npy` and `*.pt`/`*.joblib`. Lock `requirements.txt` (`torch`, `scikit-learn`, `adversarial-robustness-toolbox`, `pandas`, `numpy`, `matplotlib`, `pytest`).
* **Member 1 & Member 4 (Joint Hour-6 Freeze):** Clean CIC-IDS2017 column names, drop identifier/duplicate columns (`Destination Port`, `Fwd Header Length.1`, zero-variance columns), and **freeze the exact ordered feature list and `feature_schema.json` by Hour 6**. Member 1 pushes `X_sample.npy` (2,000 rows) and `y_sample.npy` by **Hour 6**.
* **Member 4 (Hours 6–12):** Categorize every frozen feature in `feature_schema.json` into **Immutable**, **Mutable-Integer**, **Mutable-Continuous**, or **Derived-Rate** (e.g., `Flow Bytes/s`, `Flow Packets/s`, `Packet Length Mean`).
* **Members 2, 3, & 5 (Hours 6–12):** Write `tests/test_shapes.py` and build attack/defense skeletons tested against `X_sample.npy`.
* **Gate 1 (End of Day 1):** Feature list is permanently frozen; `pytest` passes on `X_sample.npy`.

#### Day 2: Full Dataset Freeze, Baselines & Functional Constraint Projector
* **Member 1:** Execute the **day-based/session-grouped split** on CIC-IDS2017, carving out `X_train_main` (56%), `X_train_shadow` (14% for M3's surrogate), `X_val` (15%), and `X_test` (15%), plus the fixed 1,000-sample malicious subset (`X_test_mal_1k.npy`). Fit median imputer and `StandardScaler` **strictly on `X_train_main`**. Train and freeze `rf_baseline`, `ann_baseline`, and `cnn_baseline` wrapped in ART estimators.
* **Member 4:** Complete `domain_constraints.py` implementing the **four-step semantic projection** (1: inverse-transform to raw space; 2: clamp mutable features and round integers; 3: recompute deterministic rates like `Flow Bytes/s = Total Length / Flow Duration`; 4: re-scale to `StandardScaler` space) and `realism_auditor.py`. Deliver to M2, M3, and M5 by **End of Day 2**.
* **Member 2:** Integrate M4's semantic projector into ART FGSM, PGD, and DeepFool wrappers.
* **Member 3:** Train local surrogate MLP on M1's disjoint `X_train_shadow` split and launch **IDSGAN** WGAN training on the full `X_train_main` malicious flows (using GPU).
* **Member 5:** Finalize `master_benchmark.py` enforcing ASR computation strictly on $\mathcal{M}_{	ext{TP}}$ (true-positive malicious samples) and per-attack-family reporting.
* **Gate 2 (End of Day 2 — HARD FREEZE):** Dataset splits, `StandardScaler` parameters, feature list, and baseline checkpoints are locked.

#### Day 3: Baseline Attacks, Surrogate/ZOO Runs & IDSGAN Go/No-Go
* **Member 1:** Generate clean baseline metrics (Macro-F1, Attack Recall, FPR, ROC-AUC, per-family detection rates) and train the **Hardened Ensemble** (`VotingClassifier` combining RF + ANN + CNN).
* **Member 2:** Run **Unconstrained** and **M4-Projected Constrained** FGSM, PGD ($\epsilon \in \{0.05, 0.10, 0.20\}$), and DeepFool (on `X_test_mal_1k.npy`) against `ann_baseline` and `cnn_baseline`. Export adversarial sets by **Day 3 Evening** so M5 has training samples ready for Day 4.
* **Member 3:** Run Black-Box Surrogate transfer (on full `X_test`) and query-limited `ZooAttack` (on `X_test_mal_1k.npy`) against all baselines. Evaluate IDSGAN generator evasion and realism.
* **Gate 3 — IDSGAN Go/No-Go Cutoff (End of Day 3):** If IDSGAN exhibits mode collapse or fails to exceed 50% realism pass rate on `X_val`, **freeze Surrogate Transfer + Constrained ZOO** as M3's final black-box deliverables so zero time is wasted on Day 4.
* **Member 4:** Run `realism_auditor.py` on M2's unconstrained vs. projected samples and compute the **Scaled-to-Raw Epsilon Translation Table**.

#### Day 4: Defense Training (Inoculation & Feature Restriction) + Audit Completion
* **Member 5:**
  1. Train **Adversarially Inoculated ANN & CNN** using ART's `AdversarialTrainer` with M4-projected PGD.
  2. Train **Adversarially Augmented RF** by combining `X_train_main` with M2's Day 3 constrained PGD samples and M3's surrogate samples (since ART's `AdversarialTrainer` does not support scikit-learn Random Forests).
  3. Train **Restricted-Feature RF, ANN, and CNN** (dropping high-vulnerability mutable features) to empirically measure the clean-accuracy vs. robustness trade-off.
* **Member 1:** Train an **Inoculated Hardened Ensemble** combining the defended RF, ANN, and CNN checkpoints.
* **Member 2 & Member 3:** Package all baseline attack `.npy` sets and prepare adaptive attack scripts targeting M5's and M1's defended checkpoints.
* **Member 4:** Complete realism and functional-consistency audits across all M2 and M3 attack sets.
* **Gate 4 (End of Day 4):** All defended models (`rf_adv`, `ann_adv`, `cnn_adv`, `restricted_*`, `ensemble_hardened`) are frozen and pushed.

#### Day 5: Adaptive Attack Regeneration & Master Benchmark Freeze
* **Morning (Hours 96–108 — Adaptive Evaluation):** **Member 2** regenerates constrained white-box PGD attacks **directly against the defended models** (`ann_adv`, `cnn_adv`, `restricted_ann`, `restricted_cnn`, and a differentiable surrogate of `ensemble_hardened`) so the benchmark distinguishes **Non-Adaptive Transfer ASR** from **Adaptive White-Box ASR**.
* **Afternoon (Hours 108–120 — Code Freeze at Day 5 Noon):** **Member 5** runs `master_benchmark.py` across all `(Model x Defense x Attack Type)` combinations and exports finalized CSV tables and PNG plots (including raw-unit $\epsilon$-vs-ASR curves, per-attack-family breakdown, and non-adaptive vs. adaptive robustness bars).
* **Gate 5 (End of Day 5):** All code, tables, and plots are 100% frozen.

#### Day 6: Co-Authored Technical Report & Slide Deck
* **Hours 120–136 (Parallel Writing):** Each member writes their assigned report section using the frozen Day 5 tables and plots (M1: Section 1; M2: Section 2; M3: Section 3; M4: Section 4; M5: Section 5 & Master Comparison).
* **Hours 136–144 (Slide Assembly):** Each member creates 2–3 slides; **Member 1 and Member 5** jointly compile the unified PDF report and 12–15 slide presentation deck.

#### Day 7: Half-Day Contingency Buffer, Clean-Clone Verification & Rehearsal
* **Morning (Hours 144–156 — Dedicated Half-Day Slack / Reproducibility Check):** Reserved 12-hour contingency buffer to absorb any late plot revisions or environment issues, followed by a clean-clone verification (`git lfs pull && pytest && python master_benchmark.py --eval-only`).
* **Afternoon (Hours 156–164):** Conduct **two full timed rehearsals** (strict 2–3 minutes per speaker) and prepare Q&A responses on session-grouped splitting, functional constraint projection, non-adaptive vs. adaptive defense evaluation, and why RF requires offline augmentation rather than ART `AdversarialTrainer`.
* **Evening:** Final submission of report PDF, slides, and repository link.

---

### 4.3 Corrected Shared Repository Structure

```text
adversarial-ml-ids/
├── .gitattributes              # Git LFS tracking for *.npy, *.pt, *.joblib
├── requirements.txt            # torch, scikit-learn, adversarial-robustness-toolbox, pandas, numpy, matplotlib, pytest
├── config.py                   # Random seeds, paths, scaled & raw epsilon budgets, class names
├── tests/
│   └── test_shapes.py          # Merge gate: shape, NaN/Inf, and scaler-range assertions
├── data/
│   ├── data_pipeline.py        # (M1) Session/day split, shadow slice carve-out, train-only median imputer & StandardScaler
│   └── frozen_splits/          # (M1) X_sample.npy (Hour 6) + X_train_main/shadow/val/test.npy & X_test_mal_1k.npy (Day 2)
├── models/
│   ├── wrappers.py             # (M1) Unified ART SklearnClassifier / PyTorchClassifier wrappers
│   └── checkpoints/            # (M1) Frozen rf_baseline, ann_baseline, cnn_baseline
├── constraints/
│   ├── feature_schema.json     # (M4+M1) Frozen at Hour 6 Day 1: Immutable, Mutable-Int, Mutable-Cont, Derived-Rate
│   ├── domain_constraints.py   # (M4) Inverse-scale -> clamp/round -> recompute derived rates -> re-scale
│   └── realism_auditor.py      # (M4) Protocol & formula consistency auditor + raw-unit epsilon translator
├── attacks/
│   ├── whitebox_attacks.py     # (M2) ART FGSM, PGD, DeepFool (unconstrained, M4-projected, and adaptive modes)
│   ├── blackbox_attacks.py     # (M3) Shadow-trained surrogate transfer, ART ZOO (1k subset), IDSGAN (WGAN)
│   └── generated_adv/          # (M2, M3) Frozen baseline & adaptive adversarial .npy sets
├── defenses/
│   ├── defenses.py             # (M5+M1) ART AdversarialTrainer (ANN/CNN), offline-augmented RF, Restricted-Feature, Ensemble
│   └── hardened_models/        # (M5+M1) Frozen defended model checkpoints
└── evaluation/
    ├── master_benchmark.py     # (M5) Evaluates clean, non-adaptive, and adaptive ASR (on TP malicious samples) + Macro-F1
    └── results/                # (M5) Final CSV tables and PNG figures
```
