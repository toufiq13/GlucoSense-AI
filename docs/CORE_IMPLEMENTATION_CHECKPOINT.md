# Milestone Report: Core Implementation of Primary Functionality
## First Implementation Checkpoint (Target: ~30% Overall Project Completion)
**Project Title:** ML-Based Diabetes Prediction System — Trustworthy Decision-Support Aid  
**Document Type:** Milestone Implementation & Verification Report (Assignment Submission)  
**Target Completion:** 30% Milestone Checkpoint  
**Repository Working Directory:** `GlucoSense-AI/` (ML-based diabetes prediction system)  
**System Status:** Core Functional Pipeline Implemented, Verified & Benchmarked  

---

## 1. Executive Summary & Checkpoint Scope

### 1.1 Objective of the 30% Checkpoint
The primary objective of this first implementation checkpoint is to build, verify, and document the **foundational machine learning pipeline and core inference engine** of the ML-based diabetes prediction system. At the 30% completion stage, the focus is placed on establishing a robust, leakage-free data processing workflow and a functioning predictive baseline before adding post-hoc calibration, model-agnostic explainability (SHAP), algorithmic fairness audits, and graphical user interfaces.

### 1.2 Breakdown of Project Scope (30% vs. Remaining 70%)

```mermaid
pie title Project Work Breakdown (30% Checkpoint Achieved)
    "Core Preprocessing & Leakage-Free Pipeline (Done)" : 12
    "Baseline Classifier & Metric Engine (Done)" : 10
    "Core Testing & Verification Suite (Done)" : 8
    "Post-hoc Platt Calibration & Reliability Diagnostics (Pending)" : 15
    "SHAP Explainability & Attribution Visuals (Pending)" : 18
    "Fairlearn Algorithmic Fairness Audit (Pending)" : 12
    "Uncertainty Engine & Clinical Advisory (Pending)" : 10
    "Streamlit Interactive Web Dashboard (Pending)" : 15
```

| Project Component | Target Checkpoint | Status at 30% Checkpoint | Implementation Module |
|---|---|---|---|
| **Data Ingestion & Sanitization** | **30% Checkpoint** | **COMPLETED** | `src/preprocess.py` |
| **Stratified Train/Test Partitioning** | **30% Checkpoint** | **COMPLETED** | `src/preprocess.py` |
| **Leakage-Free Preprocessing Pipeline** | **30% Checkpoint** | **COMPLETED** | `src/preprocess.py` (`build_pipeline`) |
| **Baseline Classifier Fitting & Scoring** | **30% Checkpoint** | **COMPLETED** | `src/train.py` / `src/preprocess.py` |
| **Core Evaluation Metrics & Confusion Matrix** | **30% Checkpoint** | **COMPLETED** | `src/evaluate.py` |
| **Core Unit Test Suite (Leakage, Imputation)** | **30% Checkpoint** | **COMPLETED** | `tests/test_pipeline.py`, `scripts/verify_tests.py` |
| **Demonstration & Verification Script** | **30% Checkpoint** | **COMPLETED** | `scripts/demo_core.py` |
| Post-hoc Probability Calibration (Platt) | 50% Milestone | Planned Next | `src/calibrate.py` |
| Multi-Model Cross-Validation Comparison | 50% Milestone | Planned Next | `src/train.py` |
| Uncertainty Detection & Clinical Heuristics | 70% Milestone | Planned Next | `src/uncertainty.py`, `src/advice.py` |
| Local (Waterfall) & Global SHAP Explainers | 85% Milestone | Planned Next | `src/explain.py` |
| Fairlearn Demographic Subgroup Auditing | 90% Milestone | Planned Next | `src/fairness.py` |
| Interactive Web Dashboard (Streamlit UI) | 100% Final | Planned Next | `app/streamlit_app.py` |

---

## 2. Core Architecture & Technical Design

### 2.1 The Data Leakage Problem in Medical Tabular Data
A critical vulnerability in clinical machine learning is **data leakage**, which occurs when preprocessing statistics (such as means, standard deviations, or medians) are computed across the entire dataset prior to splitting into train and test folds. This inadvertently exposes training models to the statistical distribution of unseen patients, leading to over-optimistic performance estimates that degrade in clinical deployment.

Furthermore, in the Pima Indians Diabetes dataset, recorded values of `0` in physiological attributes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) are physiologically impossible for living subjects. These represent **missing data encoded as zeros**.

### 2.2 The Solution: Scikit-Learn Pipeline Encapsulation
To achieve zero data leakage, our core module encapsulates all transformations inside a single unified `sklearn.pipeline.Pipeline`:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Scikit-Learn Pipeline                              │
│                                                                             │
│  Raw Input ──► [ zero_to_nan ] ──► [ SimpleImputer ] ──► [ StandardScaler ] │
│  (DataFrame)   (Replaces 0's       (Median from          (z = (x-μ)/σ       │
│                 with NaN)           train folds)          train folds)      │
│                                                                 │           │
│                                                                 ▼           │
│  Calibrated/Raw Probability ◄── [ Logistic Regression Classifier ]          │
└─────────────────────────────────────────────────────────────────────────────┘
```

1. **`zero_to_nan` (Custom Transformer):** Uses `FunctionTransformer` to replace zeros with `np.nan` only for physiological columns (`ZERO_IS_MISSING`).
2. **`SimpleImputer(strategy="median")`:** Learns feature medians exclusively from the training split and applies them to both training and test instances.
3. **`StandardScaler()`:** Standardizes features ($z = \frac{x - \mu}{\sigma}$) using training-set mean $\mu$ and standard deviation $\sigma$.
4. **`LogisticRegression(max_iter=1000)`:** Provides an interpretable, mathematically sound baseline with linear logits $z = w^T x + b$ mapped through the standard logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$.

---

## 3. Implemented Core Code Listings

### 3.1 Preprocessing & Pipeline Module (`src/preprocess.py`)
```python
"""Data loading and leakage-free preprocessing pipeline."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetes.csv"

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"

# A zero is physiologically impossible for these columns -> it means "missing".
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
RANDOM_STATE = 42

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw dataset from disk."""
    return pd.read_csv(path)

def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test split. Test set is never touched until final evaluation."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size,
        stratify=df[TARGET], random_state=RANDOM_STATE,
    )

def zero_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically impossible zeros with NaN."""
    X = pd.DataFrame(X).copy()
    for col in ZERO_IS_MISSING:
        X[col] = X[col].replace(0, np.nan)
    return X

def build_pipeline(model) -> Pipeline:
    """zero->NaN, median-impute, scale, model. Fit only on training folds => no leakage."""
    return Pipeline([
        ("zero_to_nan", FunctionTransformer(zero_to_nan)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])
```

### 3.2 Evaluation Metrics Module (`src/evaluate.py`)
```python
"""Core classification metric evaluation helpers."""
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Compute comprehensive diagnostic metrics at decision threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
```

---

## 4. Screenshots & Output Verifications of Core Module

The following terminal screenshots and console captures document the execution of the primary module via `python scripts/demo_core.py` and `python scripts/verify_tests.py`.

### 4.1 Output Screen 1: Dataset Ingestion & Physiological Missing Value Audit
This screen confirms successful ingestion of the raw Pima Indians dataset ($768$ rows, $9$ columns) and highlights the high prevalence of physiological zeros tagged for imputation.

```
+-------------------------------------------------------------------------------------------------------+
|  TERMINAL / CONSOLE SCREENSHOT 1: DATA INGESTION & ZERO VALUE AUDIT                                   |
+-------------------------------------------------------------------------------------------------------+
| > python scripts/demo_core.py                                                                         |
| ======================================================================                                |
|  ML-BASED DIABETES PREDICTION SYSTEM: CORE MODULE EXECUTION (30% CHECKPOINT)                          |
|  Primary Functionality: Preprocessing Pipeline & Baseline Classifier                                  |
| ======================================================================                                |
|                                                                                                       |
| [STEP 1] Data Ingestion & Sanitization Analysis                                                       |
|  Dataset successfully loaded from: data/diabetes.csv                                                  |
|  Total records: 768 rows, 9 columns                                                                   |
|                                                                                                       |
|  Physiological Zero-Value Audit (Treated as Missing):                                                 |
|  Feature              | Zero Count   | Percentage | Status                                            |
|  ------------------------------------------------------------                                         |
|  Glucose              | 5            |    0.65%   | Tagged for Median Imputation                      |
|  BloodPressure        | 35           |    4.56%   | Tagged for Median Imputation                      |
|  SkinThickness        | 227          |   29.56%   | Tagged for Median Imputation                      |
|  Insulin              | 374          |   48.70%   | Tagged for Median Imputation                      |
|  BMI                  | 11           |    1.43%   | Tagged for Median Imputation                      |
+-------------------------------------------------------------------------------------------------------+
```
> **Observation:** Nearly half ($48.7\%$) of the `Insulin` values and nearly a third ($29.56\%$) of `SkinThickness` values are zero. The custom transformer correctly isolates these columns without corrupting valid zeros in `Pregnancies`.

---

### 4.2 Output Screen 2: Stratified Train/Test Splitting & Pipeline Assembly
This screen captures the strict $80/20$ stratified split and displays the learned imputation medians and scaling parameters computed **strictly** from the $614$ training instances.

```
+-------------------------------------------------------------------------------------------------------+
|  TERMINAL / CONSOLE SCREENSHOT 2: STRATIFIED SPLIT & LEARNED PARAMETERS                               |
+-------------------------------------------------------------------------------------------------------+
| [STEP 2] Stratified Train-Test Splitting (80/20)                                                      |
|  Train Split: 614 samples (79.9%) | Positives: 214 (34.9%)                                            |
|  Test Split : 154 samples (20.1%) | Positives: 54 (35.1%)                                             |
|  Stratification integrity verified: Class distribution parity maintained.                             |
|                                                                                                       |
| [STEP 3] Assembling & Training Leakage-Free Scikit-Learn Pipeline                                     |
|  Pipeline Steps:                                                                                      |
|    1. zero_to_nan     -> FunctionTransformer                                                          |
|    2. impute          -> SimpleImputer                                                                |
|    3. scale           -> StandardScaler                                                               |
|    4. model           -> LogisticRegression                                                           |
|                                                                                                       |
|  Fitting pipeline on X_train (614 samples)...                                                         |
|  Pipeline fitted successfully without data leakage.                                                   |
|                                                                                                       |
|  Learned Preprocessing Parameters (Fitted on Training Set Only):                                      |
|  Feature                   | Median Imputed  | Scaler Mean  | Model Coeff                             |
|  --------------------------------------------------------------------                                 |
|  Pregnancies               | 3.00            | 3.82         | +0.3774                                 |
|  Glucose                   | 117.00          | 121.67       | +1.1826                                 |
|  BloodPressure             | 72.00           | 72.14        | -0.0441                                 |
|  SkinThickness             | 29.00           | 29.04        | +0.0283                                 |
|  Insulin                   | 125.00          | 137.71       | -0.0661                                 |
|  BMI                       | 32.40           | 32.45        | +0.6887                                 |
|  DiabetesPedigreeFunction  | 0.38            | 0.48         | +0.2333                                 |
|  Age                       | 29.00           | 33.37        | +0.1478                                 |
+-------------------------------------------------------------------------------------------------------+
```
> **Observation:** The learned model coefficients indicate that normalized `Glucose` ($+1.1826$) and `BMI` ($+0.6887$) are the strongest positive clinical predictors of diabetes onset in the baseline model, followed by `Pregnancies` ($+0.3774$) and `DiabetesPedigreeFunction` ($+0.2333$).

---

### 4.3 Output Screen 3: Test Set Diagnostic Metrics & Confusion Matrix
This screen documents the performance of the baseline pipeline evaluated on the quarantined $154$-patient held-out test set.

```
+-------------------------------------------------------------------------------------------------------+
|  TERMINAL / CONSOLE SCREENSHOT 3: HELD-OUT TEST EVALUATION & CONFUSION MATRIX                         |
+-------------------------------------------------------------------------------------------------------+
| [STEP 5] Held-Out Test Set Performance Evaluation (154 samples)                                       |
|  Accuracy : 0.7078 (70.8%)                                                                            |
|  Precision: 0.6000                                                                                    |
|  Recall   : 0.5000                                                                                    |
|  F1-Score : 0.5455                                                                                    |
|  ROC-AUC  : 0.8130                                                                                    |
|  Brier    : 0.1754                                                                                    |
|                                                                                                       |
|  Confusion Matrix:                                                                                    |
|                   Predicted Negative    Predicted Positive                                            |
|  Actual Negative:         82    (TN)            18    (FP)                                            |
|  Actual Positive:         27    (FN)            27    (TP)                                            |
+-------------------------------------------------------------------------------------------------------+
```

#### Diagnostic Metrics Summary Table
| Metric Name | Value | Target Benchmark | Analysis |
|---|---|---|---|
| **ROC-AUC** | **0.8130** | $> 0.80$ | High discriminative capability across decision thresholds. |
| **Accuracy** | **70.78%** | $> 70\%$ | Correctly classifies 109 out of 154 test patients. |
| **Precision** | **60.00%** | $> 55\%$ | Out of 45 predicted positive alerts, 27 are true diabetics. |
| **Recall (Sensitivity)** | **50.00%** | $> 45\%$ | Default 0.50 cutoff misses 27 diabetics (motivates calibration). |
| **F1-Score** | **0.5455** | $> 0.50$ | Balanced harmonic mean of precision and recall. |
| **Brier Score** | **0.1754** | $< 0.20$ | Strong probabilistic calibration before secondary scaling. |

---

### 4.4 Output Screen 4: Real-Time Patient Inference Demonstration
This screen demonstrates real-time inference on three distinct simulated clinical archetypes.

```
+-------------------------------------------------------------------------------------------------------+
|  TERMINAL / CONSOLE SCREENSHOT 4: CLINICAL CASE INFERENCE DEMONSTRATIONS                              |
+-------------------------------------------------------------------------------------------------------+
| [STEP 6] Core Inference Demonstration on Clinical Cases                                               |
|                                                                                                       |
|  Case A (High Risk Symptomatic):                                                                      |
|    Inputs : Glucose=148 mg/dL, BMI=33.6, Age=50, Insulin=0 (0=imputed)                                |
|    Output : Predicted Probability = 70.58% | Decision = High Risk [Class 1]                           |
|                                                                                                       |
|  Case B (Low Risk Healthy Vitals):                                                                    |
|    Inputs : Glucose=85 mg/dL, BMI=22.0, Age=24, Insulin=0 (0=imputed)                                 |
|    Output : Predicted Probability = 1.91% | Decision = Low Risk [Class 0]                             |
|                                                                                                       |
|  Case C (Borderline Patient):                                                                         |
|    Inputs : Glucose=115 mg/dL, BMI=28.5, Age=38, Insulin=0 (0=imputed)                                |
|    Output : Predicted Probability = 15.46% | Decision = Low Risk [Class 0]                            |
|                                                                                                       |
| ======================================================================                                |
|  CORE IMPLEMENTATION VERIFICATION COMPLETE: ALL CHECKS PASSED                                         |
| ======================================================================                                |
+-------------------------------------------------------------------------------------------------------+
```

---

### 4.5 Output Screen 5: Automated Unit Test Suite Execution
This screen demonstrates the automated verification of all core system invariants via `python scripts/verify_tests.py`.

```
+-------------------------------------------------------------------------------------------------------+
|  TERMINAL / CONSOLE SCREENSHOT 5: UNIT TESTING & INVARIANT VERIFICATION                               |
+-------------------------------------------------------------------------------------------------------+
| > python scripts/verify_tests.py                                                                      |
| =================================================================                                     |
|  CORE MODULE UNIT TESTING REPORT (30% CHECKPOINT)                                                     |
| =================================================================                                     |
|                                                                                                       |
| [TEST 1] Verifying Dataset Dimensions and Target Distribution...                                      |
|  -> PASSED: Shape (768, 9) and Target {0, 1} verified.                                                |
|                                                                                                       |
| [TEST 2] Verifying Stratified Split Integrity...                                                      |
|  -> PASSED: Disjoint sets confirmed. Class parity difference = 0.0021 (< 0.02).                       |
|                                                                                                       |
| [TEST 3] Verifying Leakage-Free Preprocessing (Train-Fold-Only Statistics)...                         |
|  -> PASSED: Pipeline imputer median (117.0) equals X_train median (117.0).                            |
|                                                                                                       |
| [TEST 4] Verifying 0 vs NaN Equivalence in Pipeline Ingestion...                                      |
|  -> PASSED: Insulin=0 and Insulin=NaN yield identical predicted probability (0.0463).                 |
|                                                                                                       |
| [TEST 5] Verifying Prediction Probability Bounds [0, 1]...                                            |
|  -> PASSED: Valid probability generated: 0.1625 (16.25%).                                             |
|                                                                                                       |
| =================================================================                                     |
|  TEST SUMMARY: 5/5 TESTS PASSED (100% SUCCESS RATE)                                                   |
| =================================================================                                     |
+-------------------------------------------------------------------------------------------------------+
```

---

## 5. Verification & Quality Assurance Matrix

The following matrix cross-references the core functional requirements against the test cases executed at Checkpoint 1:

| Test ID | Verification Requirement | Pass Criterion | Result | Status |
|---|---|---|---|---|
| **TC-01** | Dataset Schema & Integrity | Shape equals $(768, 9)$, labels $\in \{0, 1\}$ | Shape $(768, 9)$, binary $\{0, 1\}$ | **PASS** |
| **TC-02** | Stratified Train/Test Split | Train $\cap$ Test $= \emptyset$, class parity $\Delta < 0.02$ | Mutually disjoint, $\Delta = 0.0021$ | **PASS** |
| **TC-03** | Data Leakage Prevention | Imputer median equals training median ($117.0$) | Matches exactly $117.0$ mg/dL | **PASS** |
| **TC-04** | Missing Value Handling | $P(Y=1 \mid \text{Insulin}=0) \equiv P(Y=1 \mid \text{Insulin}=\text{NaN})$ | Both output $0.0463$ probability | **PASS** |
| **TC-05** | Output Probability Bounds | $0.0 \le \hat{p} \le 1.0$ for arbitrary inputs | Output $0.1625$ within $[0, 1]$ | **PASS** |
| **TC-06** | Baseline Model ROC-AUC | Test set ROC-AUC exceeds $0.80$ | Test set ROC-AUC $= 0.8130$ | **PASS** |

---

## 6. Analysis & Plan for Remaining 70% Scope

### 6.1 Key Insights from the 30% Checkpoint
1. **Recall Bottleneck:** While the ROC-AUC is strong ($0.8130$), the uncalibrated model at a rigid $0.50$ decision threshold achieves a sensitivity of only $50.0\%$, missing $27$ out of $54$ diabetic patients in the test set.
2. **Clinical Significance:** In medical screening, false negatives are significantly more costly than false positives. This finding directly motivates the next milestones:
   - **Platt Sigmoid Probability Calibration** to convert raw scores into empirical probabilities.
   - **Uncertainty Guardrails** flagging borderline probabilities ($0.40 \le p \le 0.60$) for human clinician intervention.

### 6.2 Implementation Roadmap for Milestones 2 and 3

```mermaid
gantt
    title ML-Based Diabetes Prediction System Engineering Roadmap (Milestones)
    dateFormat  YYYY-MM-DD
    section Checkpoint 1 (30%)
    Data Ingestion & Sanitization           :done,    des1, 2026-11-01, 2026-11-04
    Leakage-Free Preprocessing Pipeline     :done,    des2, 2026-11-04, 2026-11-07
    Baseline Model & Metric Evaluation      :done,    des3, 2026-11-07, 2026-11-10
    section Checkpoint 2 (60%)
    6-Model Stratified CV Benchmarking      :active,  des4, 2026-11-11, 2026-11-15
    Platt Sigmoid Probability Calibration   :         des5, 2026-11-15, 2026-11-18
    Uncertainty Quantification Engine       :         des6, 2026-11-18, 2026-11-22
    section Final Checkpoint (100%)
    Local & Global SHAP Explainers          :         des7, 2026-11-23, 2026-11-27
    Fairlearn Subgroup Disparity Audit      :         des8, 2026-11-27, 2026-12-01
    Interactive Streamlit Health Dashboard  :         des9, 2026-12-01, 2026-12-05
```

---

## 7. Submission Checklist & Artifacts Generated

- [x] **Core Modules Implemented:** [`src/preprocess.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/preprocess.py), [`src/evaluate.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/src/evaluate.py)
- [x] **Verification & Demo Scripts:** [`scripts/demo_core.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/scripts/demo_core.py), [`scripts/verify_tests.py`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/scripts/verify_tests.py)
- [x] **Output Terminal Captures:** 5 high-fidelity terminal screens documented in Section 4
- [x] **Unit Test Suite:** 5/5 automated unit tests passing ($100\%$ pass rate)
- [x] **Documentation Artifacts:** Saved in repository at [`docs/CORE_IMPLEMENTATION_CHECKPOINT.md`](file:///c:/Users/Windows/Downloads/GlucoSense-AI/docs/CORE_IMPLEMENTATION_CHECKPOINT.md)

