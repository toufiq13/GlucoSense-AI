# System Execution & User Interface (UI) Showcase
## ML-Based Diabetes Prediction System — Smart Health Dashboard
**Document Type:** Technical Execution & User Interface Specification  
**System Status:** Fully Implemented, Calibrated & Verified  
**Interface Framework:** Streamlit 1.67, Matplotlib, SHAP, Fairlearn  
**Repository Working Directory:** `GlucoSense-AI/`  

---

## 1. Executive Summary

This document provides a visual walkthrough of the **ML-Based Diabetes Prediction System**, showcasing both backend terminal execution (model benchmarking, probability calibration, and test suite verification) and the frontend **Smart Health Dashboard** (interactive Streamlit web UI).

### Architectural Workflow Overview
```
┌──────────────────────────────┐       ┌────────────────────────────────────┐
│      CLI Execution Tier      │       │       Interactive Web UI Tier      │
│                              │       │                                    │
│  1. python -m src.train      │ ────► │  Tab 1: Risk & Local SHAP Waterfall│
│  2. pytest -v                │       │  Tab 2: Vitals & Diet/Lifestyle    │
│  3. python demo_core.py      │       │  Tab 3: Fairlearn Subgroup Audit   │
│                              │       │  Tab 4: Reliability & Benchmarks   │
└──────────────────────────────┘       └────────────────────────────────────┘
```

---

## 2. Project Execution Walkthrough (CLI & Core Pipeline)

### 2.1 Model Training, 5-Fold Stratified Cross-Validation & Calibration
Executing `python -m src.train` initiates a complete stratified 5-fold cross-validation suite across six distinct algorithm families on the training partition ($N=614$). The winning model by ROC-AUC is automatically wrapped in a 5-fold Platt Sigmoid Calibrator (`CalibratedClassifierCV`) and evaluated against the held-out test split ($N=154$).

![Terminal Training Execution](images/01_terminal_training_execution.png)

#### Execution Results & Benchmarks Breakdown:
* **Stratified 5-Fold CV Results (Training Set, $N=614$):**
  * **Logistic Regression:** $\text{ROC-AUC} = \mathbf{0.843 \pm 0.019}$ *(Selected Best Model)*
  * **SVM (RBF Kernel):** $\text{ROC-AUC} = 0.833 \pm 0.023$
  * **K-Nearest Neighbors ($k=15$):** $\text{ROC-AUC} = 0.832 \pm 0.030$
  * **Gaussian Naive Bayes:** $\text{ROC-AUC} = 0.828 \pm 0.010$
  * **Random Forest ($300$ trees):** $\text{ROC-AUC} = 0.827 \pm 0.025$
  * **Decision Tree (depth $5$):** $\text{ROC-AUC} = 0.771 \pm 0.029$
* **Held-Out Test Set Performance ($N=154$):**
  * **ROC-AUC:** $0.812$ (Consistently high discrimination on unseen patients).
  * **Brier Score Loss:** Reduced from $0.1754$ down to $\mathbf{0.1732}$ following Platt calibration.
  * **Confusion Matrix:** $82$ True Negatives, $18$ False Positives, $28$ False Negatives, $26$ True Positives.

---

### 2.2 Automated Unit Testing & Invariant Verification Suite
Automated regression tests in [`tests/test_pipeline.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/tests/test_pipeline.py) verify data integrity, non-leakage constraints, probability bounds, and boundary uncertainty detection.

![Pytest Execution Screen](images/05_unit_tests_execution.png)

#### Verified Invariants:
1. `test_dataset_shape`: Validates exact $768 \times 9$ shape and binary $\{0, 1\}$ target labels.
2. `test_split_is_stratified_and_disjoint`: Ensures train and test splits have mutually disjoint indices and class parity within $\pm 0.02$.
3. `test_no_leakage_imputer_uses_train_only`: Proves that pipeline imputation medians equal $X_{\text{train}}$ statistics rather than global statistics.
4. `test_zero_treated_as_missing`: Guarantees identical risk probabilities when physiological features are passed as `0` or `np.nan`.
5. `test_calibration_does_not_hurt_brier`: Confirms post-hoc calibration preserves or improves probability goodness-of-fit.
6. `test_uncertainty_flags_borderline_and_oor`: Confirms boundary alerts at $p=0.50$ and out-of-range detection for extreme vitals.

---

## 3. Smart Health Dashboard: User Interface (UI) Walkthrough

The web dashboard is launched using:
```bash
streamlit run app/streamlit_app.py
```

### 3.1 UI Tab 1: Calibrated Risk Assessment, Uncertainty Detection & SHAP Waterfall
Tab 1 serves as the primary diagnostic screen. The left sidebar provides real-time patient vital input controls, and the main canvas immediately updates with calibrated probabilities, confidence scores, and local feature attribution.

![UI Tab 1: Risk & SHAP Waterfall](images/02_ui_tab1_risk_shap_waterfall.png)

#### Key UI Elements in Tab 1:
1. **Interactive Sidebar:** Numeric steppers for all 8 clinical parameters (Glucose, Diastolic BP, Skinfold, Insulin, BMI, Pedigree, Age, Pregnancies) with automated zero-imputation reminders.
2. **Top Metric Cards:**
   * **Calibrated Diabetes Risk ($71\%$):** Clear percentage risk calibrated via Platt scaling.
   * **Prediction Category:** Classified as **Higher Risk** ($\ge 50\%$).
   * **Model Confidence ($41\%$):** Quantified as normalized distance from the 50% decision boundary ($2 \cdot |p - 0.5|$).
3. **Uncertainty Alert Banner:** Flags predictions near the decision boundary ($0.40 \le p \le 0.60$) or instances where vital parameters rely on imputed values.
4. **Local SHAP Waterfall Attribution:** Visualizes the contribution of each feature relative to the population base risk ($\mathbb{E}[f(X)] = 0.35$). Red horizontal bars push risk upwards (`Glucose=148` adds $+0.22$, `BMI=33.6` adds $+0.12$), while blue bars push risk downward.

---

### 3.2 UI Tab 2: Clinical Vitals Triage & Personalized Diet / Lifestyle Guidance
Tab 2 translates machine learning risk scores into rule-based, interpretable clinical biomarkers and customized lifestyle recommendations.

![UI Tab 2: Health Assessment & Diet](images/03_ui_tab2_assessment_diet.png)

#### Key UI Elements in Tab 2:
1. **Biomarker Traffic-Light Badges:**
   * `[HIGH]` **Glucose (148 mg/dL):** Diabetic fasting range ($\ge 126\text{ mg/dL}$).
   * `[HIGH]` **BMI (33.6):** Obese classification ($\ge 30.0$).
   * `[NORMAL]` **Diastolic BP (72 mmHg):** Healthy cardiovascular range ($< 80\text{ mmHg}$).
   * `[WATCH]` **Age (50 years):** Increased screening urgency due to elevated baseline risk over 45.
2. **Dietary Recommendations:** Automated suggestions advising 50% non-starchy vegetable plate composition, complex carbohydrates, elimination of sugary beverages, and even carbohydrate spacing across meals.
3. **Lifestyle & Actionable Next Steps:** Recommends 150 minutes of weekly moderate aerobic activity, a 5–7% weight loss target, and an immediate clinical referral for laboratory fasting glucose and HbA1c testing.

---

### 3.3 UI Tab 3 & 4: Subgroup Algorithmic Fairness & Model Calibration
Tabs 3 and 4 provide regulatory and technical transparency, exposing demographic subgroup performance disparities and probability reliability curves.

![UI Tab 3 and 4: Fairness & Calibration](images/04_ui_tab3_and_4_fairness_calibration.png)

#### Key UI Elements in Tabs 3 and 4:
1. **Subgroup Fairness Audit (Fairlearn - Tab 3):**
   * **Age Bands ($21–30$, $31–45$, $46+$):** Displays sample sizes ($n$), accuracy, sensitivity (TPR), false positive rate (FPR), and selection rate.
   * **Disparity Gaps:** Highlights a sensitivity gap ($0.267$), alerting clinicians that younger patients ($21–30$) experience lower recall ($0.333$) under the default 0.50 threshold.
   * **BMI Categories (Normal, Overweight, Obese):** Evaluates parity across body mass index classifications.
2. **Probability Calibration Reliability Curve (Tab 4):**
   * Plots mean predicted probability against observed fraction of positive diabetic cases across quantile bins.
   * Shows how post-hoc Platt Sigmoid calibration (blue curve) pulls probability estimates toward the ideal 45-degree diagonal compared to uncalibrated raw scores (orange curve).

---

## 4. Summary Matrix of Captured Execution Artifacts

| Artifact Name | Visual Capture Reference | Source Code / Origin | Function in System |
|---|---|---|---|
| **CV Benchmark & Training** | `01_terminal_training_execution.png` | [`src/train.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/train.py) | 5-fold CV model selection & Platt scaling |
| **Test Suite Verification** | `05_unit_tests_execution.png` | [`tests/test_pipeline.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/tests/test_pipeline.py) | Regression testing for non-leakage & bounds |
| **Risk & SHAP Waterfall** | `02_ui_tab1_risk_shap_waterfall.png` | [`app/streamlit_app.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/app/streamlit_app.py) | Primary inference, confidence & SHAP |
| **Vitals & Diet Plan** | `03_ui_tab2_assessment_diet.png` | [`src/advice.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/advice.py) | Clinical biomarker assessment & diet rules |
| **Fairness & Calibration** | `04_ui_tab3_and_4_fairness_calibration.png` | [`src/fairness.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/fairness.py), [`src/calibrate.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/calibrate.py) | Subgroup equity auditing & reliability curves |

All visual captures are generated at 150 DPI and can be directly included in project presentation decks, submission documents, or demonstration portfolios.

