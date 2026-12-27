# REVA University — RIO Internship Presentation Deck
## Module: ML-Based Diabetes Prediction System

---

### Slide 1: Title Slide

* **Title:** ML-Based Diabetes Prediction System: Core Preprocessing & Decision-Support Pipeline
* **Subtitle:** RIO Internship Presentation | REVA University
* **Presenter:** `[Student Name]` | **SRN:** `[SRN]` | **Programme & Semester:** B.Tech CSE / AIML, 7th/8th Semester
* **Faculty Guide:** `[Faculty Guide Name]`
* **Context:** REVA Internship Opportunities (RIO) | November 2026

---

### Slide 2: Organisation and Team

* **Header:** Organisation and Team | RIO Internship Presentation
* **The RIO Center:**
  * **Role & Domain:** REVA Internship Opportunities (RIO) is an experiential learning and industry-immersion cell at REVA University facilitating industry-aligned applied software engineering and AI projects.
  * **Mission:** Equips engineering students with enterprise software practices, real-world development workflows, and production-grade coding standards.
* **My Team:**
  * **Domain:** Healthcare AI & Applied Machine Learning Division.
  * **Reporting Structure:** Report to Project Mentor / Technical Lead; team consists of 4 student developers collaborating on end-to-end clinical decision-support modules.
  * **Module Responsibility:** Core Data Ingestion, Leakage-Free Preprocessing Pipeline, and Baseline Classification Architecture.
* **How the Team Works:**
  * **Rhythm:** Daily 15-minute morning stand-ups (blockers, yesterday's progress, today's goals); weekly sprint reviews and code audits every Friday.
  * **Collaboration Tools:** GitHub for Git Flow branching and Pull Request reviews; Jira/Trello for sprint task tracking; Discord/Slack for async communication.
  * **Real Example:** During Week 2, our stand-up identified data leakage risks when calculating imputation medians across the entire dataset. We resolved this by refactoring preprocessing into an encapsulated `sklearn.pipeline.Pipeline` evaluated exclusively on training folds.

---

### Slide 3: Assigned Module and Problem Statement

* **Header:** Assigned Module and Problem Statement | RIO Internship Presentation
* **Problem and Users:**
  * **The Clinical Problem:** Undiagnosed Type 2 Diabetes is a leading global health concern. Traditional ML models often fail in clinical environments due to **data leakage**, uncalibrated probability scores, black-box predictions, and silent failures on borderline/out-of-distribution cases.
  * **Target Users:** Primary care clinicians, community health workers, and medical researchers seeking an interpretable, transparent decision-support aid.
  * **What Success Looks Like (Measurable Outcome):** 
    * A 100% leakage-free pipeline with **ROC-AUC $\ge 0.81$** and Brier calibration score $< 0.18$.
    * Zero-imputation for physiologically impossible zeros (Glucose, BP, Insulin, Skin thickness, BMI) and real-time uncertainty detection for borderline probabilities ($0.40 \le p \le 0.60$).
* **System Context & Module Block Diagram:**

```
+-----------------------------------------------------------------------------------------+
|                              OVERALL HEALTHCARE PLATFORM                                |
|                                                                                         |
|  [ Electronic Health Records / Patient Data Ingestion ]                                 |
|                             │                                                           |
|                             ▼                                                           |
|  ┌───────────────────────────────────────────────────────────────────────────────────┐  |
|  │                       *** MY ASSIGNED CORE MODULE ***                             │  |
|  │                                                                                   │  |
|  │  [ Physiological Zero-Audit ] ──► [ Custom Zero-to-NaN FunctionTransformer ]      │  |
|  │                                                     │                             │  |
|  │  [ SimpleImputer (Median) ]   ◄─────────────────────┘                             │  |
|  │            │                                                                      │  |
|  │            ▼                                                                      │  |
|  │  [ StandardScaler (Z-Score) ] ──► [ Logistic Regression Classifier ]              │  |
|  └─────────────────────────────────────────┬─────────────────────────────────────────┘  |
|                                            │                                            |
|                                            ▼                                            |
|  [ Downstream: Platt Sigmoid Calibration | SHAP Explainability | Streamlit UI ]         |
+-----------------------------------------------------------------------------------------+
```

---

### Slide 4: Tech Stack and My Contribution

* **Header:** Tech Stack and My Contribution | RIO Internship Presentation
* **Technology Matrix:**

| Layer | Technology | Used For |
|---|---|---|
| **Front End** | Streamlit 1.67, Matplotlib | Interactive clinical dashboard, input widgets, SHAP waterfall rendering |
| **Back End** | Python 3.13, Scikit-Learn 1.9, NumPy, Pandas | Leakage-free `Pipeline`, stratified splitting, model fitting, metric evaluation |
| **Explainability & Trust** | SHAP 0.54, Fairlearn 0.15 | Shapley feature attribution, algorithmic fairness across age & BMI subgroups |
| **Database / Storage** | Tabular CSV, Joblib Serialization | Pima Indians Diabetes dataset, persistence of trained pipelines (`model.joblib`) |
| **Tools & CI/CD** | Git, GitHub, Pytest, VS Code | Version control, branch policies, regression tests, automated verification |

* **What I Built / Tested (Week-by-Week Milestones):**
  * **Week 1:** Analyzed Pima dataset ($768$ rows, $8$ features); audited missingness disguised as physiological zeros ($48.7\%$ Insulin, $29.6\%$ Skin thickness, $4.6\%$ BP).
  * **Week 2:** Designed and implemented `src/preprocess.py` featuring custom `FunctionTransformer(zero_to_nan)`, `SimpleImputer(median)`, and `StandardScaler` inside a single unified Scikit-Learn `Pipeline`.
  * **Week 3:** Established 80/20 stratified partitioning ($614$ train / $154$ test); trained baseline Logistic Regression achieving **ROC-AUC of 0.8130** and Accuracy of $70.78\%$.
  * **Week 4:** Built `src/evaluate.py` diagnostic metric suite (Precision, Recall, F1, Brier loss, Confusion Matrix) and authored automated unit tests in `scripts/verify_tests.py` passing with $100\%$ success rate.

---

### Slide 5: Fundamentals: Baseline vs Now

* **Header:** Fundamentals: Baseline vs Now | RIO Internship Presentation
* **Competency Growth Matrix:**

| Computer Science Area | Baseline (1-5) | Now (1-5) | What I Did to Improve |
|---|:---:|:---:|---|
| **Data Structures & Algorithms** | 3/5 | **4/5** | Applied NumPy vectorized matrix transformations, dictionary lookups for $O(1)$ plausibility checks, and stratified K-fold partitioning algorithms. |
| **Operating Systems** | 2/5 | **4/5** | Learned environment variables management, process execution, Windows PowerShell scripting, subprocess handling, and virtual environment isolation (`venv`). |
| **DBMS / Data Handling** | 3/5 | **4/5** | Handled data integrity issues (physiological zero vs. missing values), Pandas indexing, imputation strategies, schema validation, and serialized storage. |
| **Computer Networks** | 3/5 | **3.5/5** | Understood client-server communication in web frameworks (Streamlit WebSocket communication, port binding, and local server routing). |
| **Assigned Tech Stack (ML / Scikit-Learn)** | 2.5/5 | **4.5/5** | Mastered Scikit-Learn custom transformers, pipelines, classification metrics (ROC-AUC, Brier score), cross-validation, and non-leakage constraints. |

---

### Slide 6: Workplace Practices and Industry Tools

* **Header:** Workplace Practices and Industry Tools | RIO Internship Presentation
* **Coding and Documentation Standards:**
  * **PEP 8 Compliance & Typing:** Enforced explicit Python type annotations (`Path`, `pd.DataFrame`, `dict`, `Tuple`) and modular function docstrings across all scripts.
  * **Branching & Commits:** Adopted Git Flow (`main`, `feature/preprocessing`, `feature/metrics`); used conventional commit messages (`feat: add zero-to-nan pipeline transformer`, `test: verify disjoint train-test split`).
  * **Documentation:** Maintained high-quality `README.md`, architectural flowcharts, and detailed design documentation (`docs/DETAILED_DESIGN_DOCUMENT.md`).
* **Certification / Course:**
  * **Course Name:** Applied Machine Learning & Model Evaluation in Python
  * **Provider:** Coursera / DeepLearning.AI
  * **Progress & Target:** **85% completed** | Expected completion: End of November 2026
* **Industry Tools Table:**

| Tool | Used For | Evidence / Artifact |
|---|---|---|
| **Git / GitHub** | Branching, atomic commits, pull requests | Feature branches, clean commit log in workspace `.git` |
| **Scikit-Learn** | Pipeline building & metric calculation | `src/preprocess.py`, `src/evaluate.py` |
| **Pytest / Test Runner** | Unit testing data leakage & bounds | `scripts/verify_tests.py` ($5/5$ tests passing) |
| **VS Code / Shell** | IDE, syntax validation, debugging | Multi-file modular Python project workspace |

---

### Slide 7: Reflection and Key Learnings

* **Header:** Reflection and Key Learnings | RIO Internship Presentation
* **Technical Growth:**
  * **Leakage-Free Architecture:** Gained deep practical insight into why standard preprocessing outside pipelines corrupts machine learning validation in healthcare.
  * **Probabilistic Thinking:** Understood that high accuracy alone is insufficient; probabilities must reflect real-world event frequencies (calibration and Brier score loss).
* **Professional Growth:**
  * **Engineering Discipline:** Transitioned from writing loose, single-file scripts to writing modular, test-driven, maintainable enterprise Python code.
  * **Time & Task Management:** Successfully completed Checkpoint 1 (30% core functionality) on schedule through daily task breakdown and code reviews.
* **Challenge and Response:**
  * **The Challenge:** Handling physiological zeros in the dataset without dropping $48\%$ of patients who had missing `Insulin` readings, while preventing data leakage during imputation.
  * **Action Taken:** Developed a custom `zero_to_nan` transformer combined with `SimpleImputer(strategy="median")` encapsulated within `Pipeline`, ensuring median values were calculated exclusively on training folds.
  * **Result:** Achieved $100\%$ valid records without discarding patient samples, maintaining identical test probabilities for `0` and `NaN` inputs verified via automated unit testing.

---

### Slide 8: What Next and Thank You

* **Header:** What Next and Thank You | RIO Internship Presentation
* **Next Steps:**
  * **Remaining Internship Phase:** Implement Milestone 2 (~60%) — 5-fold cross-validation comparison across 6 classifiers and post-hoc Platt sigmoid probability calibration.
  * **Final Project Deliverable:** Integrate model-agnostic SHAP local explanations, Fairlearn subgroup audits, and launch the interactive Streamlit health dashboard.
  * **Placement Readiness:** Consolidate this end-to-end ML engineering project into my portfolio and resume for upcoming campus placement technical interviews.

---

### Contact & Q&A
* **Thank You! Any Questions?**
* **Presenter:** `[Student Name]`
* **Email:** `[student.name]@reva.edu.in`
* **LinkedIn:** `linkedin.com/in/[your-profile]`
* **GitHub Repository:** `github.com/[your-handle]/GlucoSense-AI`

