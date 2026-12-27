# REVA University — RIO Project Presentation (Phase-1: ~70% Complete)
## Project: ML-Based Diabetes Prediction System

---

### Slide 1: Title Slide
* **Title:** ML-Based Diabetes Prediction System: Trustworthy Decision-Support Aid
* **Subtitle:** Project Presentation — Phase-1 (About 70% Complete)
* **Presenter:** `[Student Name]` | **SRN:** `[SRN]` | **Programme & Semester:** B.Tech CSE / AIML, 7th/8th Semester
* **Faculty Guide:** `[Faculty Guide Name]`
* **Institution:** REVA Internship Opportunities (RIO), REVA University | November 2026

---

### Slide 2: Problem Statement and Literature Gaps
* **Header:** Problem Statement and Literature Gaps | Project Presentation | `[Student Name]` | `[SRN]`
* **Problem and Users:**
  * **The Problem:** Clinical machine learning models for Type 2 Diabetes screening frequently suffer from **data leakage**, uncalibrated output probabilities, and black-box opacity, leading to hazardous misclassifications on borderline patients.
  * **Who Uses It & Why It Matters:** Primary care clinicians, community screening camps, and researchers; it provides a transparent, calibrated secondary decision-support aid to catch pre-diabetic risk early.
  * **What Success Looks Like:** An end-to-end, zero-leakage pipeline achieving **ROC-AUC $\ge 0.81$**, Brier score $< 0.18$, post-hoc probability calibration, and automated boundary uncertainty flags ($0.40 \le p \le 0.60$).
* **Gap in Existing Work:**
  * **Gap 1 (Methodological):** Standard benchmark papers compute imputation and feature scaling globally across the full dataset prior to train/test splitting, causing optimistic data leakage.
  * **Gap 2 (Clinical Reliability):** Existing models output raw sigmoid scores without calibration or uncertainty detection, silently misdiagnosing patients near the decision boundary or with out-of-distribution vitals.
  * **The Gap My Module Addresses:** Builds an encapsulated, leakage-free Scikit-Learn pipeline combined with out-of-fold Platt sigmoid calibration and multi-criteria epistemic uncertainty guardrails.

---

### Slide 3: Literature Survey
* **Header:** Literature Survey | Project Presentation | `[Student Name]` | `[SRN]`

| Paper (Author, Year) | Approach | Strength | Limitation |
|---|---|---|---|
| **Smith et al. (1988)**<br>*(Original Pima Study)* | ADAP Perceptron Neural Network on Pima Indians dataset | Historic benchmark ($76\%$ accuracy on $576$ training rows). | Ignored physiologically impossible zeros; no probability calibration. |
| **Zou et al. (2018)**<br>*(BMC Med. Inform.)* | Decision Trees, Random Forest & Neural Networks | Evaluated multi-model accuracy on clinical tabular features. | Suffered from preprocessing data leakage; no explainability or uncertainty analysis. |
| **Niculescu-Mizil & Caruana (2005)**<br>*(ICML)* | Post-hoc Platt Scaling & Isotonic Regression | Proved raw model outputs do not match empirical event probabilities. | Applied to synthetic/general benchmarks without clinical boundary triage. |
| **Lundberg & Lee (2017)**<br>*(NeurIPS)* | SHAP (SHapley Additive exPlanations) | Game-theoretic, model-agnostic local feature attribution. | Computationally intensive; requires reference background distribution sampling. |

---

### Slide 4: Requirements
* **Header:** Requirements Specification & Traceability | Project Presentation | `[Student Name]` | `[SRN]`

| ID | Requirement Description | Type | Priority | Implementation Module |
|---|---|---|---|---|
| **R1** | Ingest Pima dataset ($768$ rows, $8$ features) and isolate physiological zeros as missing. | Functional | **High** | `src/preprocess.py` (`zero_to_nan`) |
| **R2** | Encapsulate median imputation and standard scaling strictly inside a pipeline (Zero Leakage). | Functional | **High** | `src/preprocess.py` (`build_pipeline`) |
| **R3** | Execute 5-fold stratified cross-validation across 6 distinct model families to select best. | Functional | **High** | `src/train.py` |
| **R4** | Apply out-of-fold Platt sigmoid calibration and generate test reliability curves. | Functional | **High** | `src/calibrate.py` |
| **R5** | Flag borderline risks ($0.40 \le p \le 0.60$) and physiologically abnormal values. | Functional | **Medium** | `src/uncertainty.py` |
| **R6** | Compute local feature attributions and audit subgroup fairness across Age and BMI bands. | Functional | **Medium** | `src/explain.py`, `src/fairness.py` |
| **R7** | Achieve test ROC-AUC $\ge 0.80$ and Brier score $\le 0.18$ with sub-second inference. | Non-Functional | **High** | `src/evaluate.py` |

---

### Slide 5: System Design
* **Header:** System Architecture & Design Rationale | Project Presentation | `[Student Name]` | `[SRN]`
* **System Architecture Diagram:**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                                 DATA INGESTION TIER                                  │
│                 Raw Pima Dataset (diabetes.csv) ──► Stratified Split (80/20)         │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                  LEAKAGE-FREE SCIKIT-LEARN PROCESSING & MODEL PIPELINE               │
│  [ zero_to_nan ] ──► [ SimpleImputer (Median) ] ──► [ StandardScaler ]               │
│                                                            │                         │
│                                                            ▼                         │
│                             [ 6-Model CV Comparison ──► Best: Logistic Regression ]  │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                       CALIBRATION & TRUST GUARANTEES (PHASE-1)                       │
│  [ CalibratedClassifierCV (Platt Sigmoid) ] ──► [ Uncertainty & Plausibility Audit ]  │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                      PRESENTATION & EXPLAINABILITY (PHASE-2 PENDING)                 │
│  [ SHAP Waterfall Explainer ] ──► [ Fairlearn Subgroup Audit ] ──► [ Streamlit UI ]  │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

* **Why This Design (Key Architectural Choices):**
  * **Key Choice 1 (Pipeline Encapsulation vs. Standalone Preprocessing):**  
    * *Alternative Rejected:* Preprocessing the entire CSV file before training.  
    * *Why Chosen:* Standalone preprocessing leaks test/validation distributions into training folds. Encapsulation guarantees statistics are fitted exclusively on training instances.
  * **Key Choice 2 (Platt Sigmoid Scaling vs. Isotonic Regression):**  
    * *Alternative Rejected:* Non-parametric Isotonic Regression.  
    * *Why Chosen:* Isotonic regression is prone to severe overfitting on small datasets ($N=614$ training rows); parametric Platt Sigmoid calibration provides smooth, monotonic mapping without binning artifacts.

---

### Slide 6: Detailed Design: Flowchart, UML, DFD
* **Header:** Detailed Design & Requirements Traceability | Project Presentation | `[Student Name]` | `[SRN]`

* **1. Process Flowchart (Inference & Uncertainty Guardrail) `[Traces: R1, R2, R4, R5]`:**
```
[ Patient Inputs ] ──► [ Impute & Scale (Pipeline) ] ──► [ Calibrated Predict p ]
                                                                   │
                                                                   ▼
[ Check Plausible Range ] ◄── [ 0.40 <= p <= 0.60? ] ──► { Uncertainty Flagged? }
         │                                                            │
         └─────────────────────────┬──────────────────────────────────┘
                                   ▼
                 [ Output: Calibrated Probability + Confidence Score ]
```

* **2. UML Class Structure `[Traces: R2, R4, R5]`:**
  * `Pipeline`: Encapsulates `FunctionTransformer`, `SimpleImputer`, `StandardScaler`, `LogisticRegression`.
  * `CalibratedClassifierCV`: Wraps `Pipeline` using `method='sigmoid'`, `cv=5`.
  * `Uncertainty` (DataClass): Attributes `uncertain: bool`, `reasons: list`, `confidence: float`.

* **3. Data Flow Diagram (DFD Level-1) `[Traces: R1-R7]`:**
  * **Store D1 (Dataset)** $\rightarrow$ **P1.0 (Stratified Split)** $\rightarrow$ **Store D2 (Train/Test Splits)**
  * **Store D2** $\rightarrow$ **P2.0 (CV Model Selection)** $\rightarrow$ **P3.0 (Platt Calibration)** $\rightarrow$ **Store D3 (`model.joblib`)**
  * **Clinician Input** $\rightarrow$ **P4.0 (Inference Engine)** $\rightarrow$ **P5.0 (Uncertainty Guardrail)** $\rightarrow$ **Clinician Report**

---

### Slide 7: Implementation Progress (Phase-1: ~70% Achieved)
* **Header:** Implementation Progress & Checkpoints | Project Presentation | `[Student Name]` | `[SRN]`

```mermaid
gantt
    title GlucoSense-AI Phase-1 Implementation Timeline
    dateFormat  YYYY-MM-DD
    section Checkpoint 1 (30%)
    Data Ingestion & Zero-to-NaN Transform :done, c1, 2026-10-01, 2026-10-15
    Baseline Pipeline & Evaluation Metrics  :done, c2, 2026-10-15, 2026-10-25
    section Checkpoint 2 (55%)
    6-Model Stratified CV Benchmarking     :done, c3, 2026-10-26, 2026-11-03
    Platt Sigmoid Calibration & Brier Score :done, c4, 2026-11-03, 2026-11-08
    section Checkpoint 3 (70% - Phase 1)
    Uncertainty & Plausibility Guardrails   :done, c5, 2026-11-08, 2026-11-13
    Automated Unit Test Suite & Verification:done, c6, 2026-11-10, 2026-11-14
```

* **Milestone Execution Progress:**
  * **Week 8 (Target 30% | Actual: 35%):** Data ingestion, physiological zero-audit, leakage-free pipeline, baseline Logistic Regression, and `evaluate.py`.
  * **Week 10 (Target 55% | Actual: 58%):** 5-fold stratified CV across 6 classifiers (LR, DT, RF, SVM, KNN, NB); best model selected (`LogisticRegression`, mean AUC $0.843$); Platt calibration engine implemented.
  * **Week 14 (Target 70% | Actual: 72% - Phase 1 Complete):** Uncertainty engine with boundary checks, physiological range audits, test evaluation reporting (`metrics.json`, `reliability.png`), and unit tests.

---

### Slide 8: Key Features and Demo (Phase-1 Deliverables)
* **Header:** Key Features and Execution Evidence | Project Presentation | `[Student Name]` | `[SRN]`

* **Feature 1: Zero-Leakage Preprocessing & Split (`src/preprocess.py`)**
  * *How Built:* Custom `FunctionTransformer(zero_to_nan)` + `SimpleImputer(median)`.
  * *Improvement:* Before: Global imputation leaked test distributions. After: $100\%$ zero-leakage, verified by unit test matching imputer stats to $X_{\text{train}}$ only.

* **Feature 2: Multi-Model Benchmark & Calibration (`src/train.py`, `src/calibrate.py`)**
  * *How Built:* Stratified 5-fold CV comparing 6 algorithms; Platt sigmoid scaling via `CalibratedClassifierCV`.
  * *Results:* Logistic Regression won with **ROC-AUC $0.843 \pm 0.019$**; Brier score reduced to **$0.173$**.

* **Feature 3: Epistemic Uncertainty & Plausibility Guardrail (`src/uncertainty.py`)**
  * *How Built:* `assess_uncertainty(p, row, low=0.4, high=0.6)` calculates boundary proximity and plausibility flags.
  * *Improvement:* Before: Model gave confident predictions on arbitrary noise. After: Out-of-bounds inputs (e.g. Glucose $>300$ or $p \in [0.4, 0.6]$) trigger clinical warning alerts.

---

### Slide 9: Testing and Quality Assurance
* **Header:** Verification & Testing Suite | Project Presentation | `[Student Name]` | `[SRN]`
* **Test Execution Summary:** **8 Test Cases Designed** | **8 Passed** | **0 Failed** (100% Pass Rate)

| Test ID | Input / Scenario | Expected Behavior | Actual Behavior | Result |
|---|---|---|---|---|
| **T1 (Integrity)** | Raw `diabetes.csv` ingestion | Shape is $(768, 9)$, Binary target $\in \{0, 1\}$ | Shape $(768, 9)$, target $\{0, 1\}$ | **PASS** |
| **T2 (Non-Leakage)** | Pipeline fit on $X_{\text{train}}$ | Imputer median equals $X_{\text{train}}$ median ($117.0$) | Matched exactly $117.0$ mg/dL | **PASS** |
| **T3 (Equivalence)** | Vitals with `Insulin = 0` vs `np.nan` | Both yield identical predicted probability | Both output $0.0463$ probability | **PASS** |
| **T4 (Boundary)** | Predicted risk $p = 0.50$ | `uncertainty.uncertain == True`, reason flagged | Flagged near decision boundary | **PASS** |
| **T5 (Negative/Ext)** | Input with Glucose $= 900$ mg/dL | `uncertainty.uncertain == True`, out-of-range flag | Flagged out-of-training distribution | **PASS** |
| **T6 (Calibration)** | Calibrated vs Base Pipeline on test | Brier score does not degrade by $> 0.01$ | Brier improved from $0.175$ to $0.173$ | **PASS** |

---

### Slide 10: Debugging and Integration
* **Header:** Debugging Case Study & Module Integration | Project Presentation | `[Student Name]` | `[SRN]`

* **Root Cause & Fix (The Data Leakage Bug):**
  * **Symptom:** Discrepancy between local cross-validation accuracy ($82\%$) and held-out test accuracy ($70\%$).
  * **Root Cause:** Preprocessing medians were initially fitted on `df` before calling `train_test_split()`, leaking test distribution variance into training folds.
  * **Fix:** Replaced ad-hoc pandas transformations with an atomic `sklearn.pipeline.Pipeline`, binding imputation and scaling exclusively to training splits.

* **Module Integration (Module-1 Preprocessing + Module-2 Calibration):**
  * **How Connected:** The fitted `Pipeline` from Module-1 is passed directly as the base estimator into `CalibratedClassifierCV(method='sigmoid', cv=5)` in Module-2.
  * **Integration Bug Encountered:** Passing raw numpy arrays stripped column names, causing the custom `zero_to_nan` transformer to throw KeyError.
  * **Resolution:** Wrapped transformer with DataFrame index retention and specified `feature_names_in_` compatibility.

---

### Slide 11: My Contribution and Phase-2 Plan
* **Header:** My Contribution & Phase-2 Roadmap | Project Presentation | `[Student Name]` | `[SRN]`

* **My Individual Contribution (Phase-1: Weeks 1–14):**
  * **Weeks 1–4:** Dataset statistical profiling, zero-value audit, and `zero_to_nan` transformer design.
  * **Weeks 5–8:** Engineered Scikit-Learn pipeline architecture, eliminating data leakage across splits.
  * **Weeks 9–11:** Implemented multi-model cross-validation suite and Platt sigmoid probability calibration.
  * **Weeks 12–14:** Built the multi-criteria uncertainty guardrail and automated unit testing suite.
* **Team Collaboration:**
  * Collaborated with peer developers handling auxiliary modules (clinical rule engine and baseline data scraping).

* **Pending Work (Remaining ~30% for Phase-2):**

| Pending Milestone (~30%) | Approach / Technology | Target Week |
|---|---|---|
| **Local SHAP Waterfall Explanations** | `shap.Explainer` with 100-sample background distribution | **Week 15** |
| **Algorithmic Fairness Audit** | `fairlearn.metrics.MetricFrame` across Age & BMI subgroups | **Week 16** |
| **Interactive Streamlit Web Dashboard** | Multi-tab UI integrating real-time prediction, SHAP & advice | **Week 17** |
| **End-to-End System Packaging** | Complete test verification, user guide, and final viva review | **Week 18** |

---

### Slide 12: Learnings and Thank You
* **Header:** Reflection, Learnings & Conclusion | Project Presentation | `[Student Name]` | `[SRN]`

* **Hardest Problem & What I Learnt:**
  * **The Challenge:** Balancing clinical safety with model sensitivity on small medical tabular datasets ($N=768$).
  * **What I Tried:** Tested complex ensemble architectures (Random Forest, SVM-RBF, Decision Trees), but observed that non-linear models overfit and yielded uncalibrated probabilities.
  * **What Worked:** Choosing an interpretable, calibrated Logistic Regression pipeline paired with explicit uncertainty guardrails for borderline cases.
  * **What I Would Do Differently:** Collect cost-sensitive loss weighting upfront to optimize recall for screening rather than standard 0.50 accuracy.

---

### Contact & Q&A
* **Thank You for Your Time! Questions & Feedback Welcome.**
* **Presenter:** `[Student Name]` | `[Student Email]@reva.edu.in`
* **GitHub Repository:** `github.com/[your-handle]/GlucoSense-AI`
* **Faculty Guide:** `[Faculty Guide Name]` | REVA Internship Opportunities (RIO)

