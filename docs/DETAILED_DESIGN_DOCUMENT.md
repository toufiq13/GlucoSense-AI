# Detailed Design Document (DDD) / Module Specification
## Project: GlucoSense-AI — Trustworthy Diabetes Risk Decision-Support System
**Document Version:** 2.0  
**Document Identifier:** DDD-GLUCO-AI-2026-V2  
**Academic Module / Subject:** Software Architecture, Design Patterns & Applied Machine Learning  
**Classification:** Academic / Engineering Design Specification  
**Status:** Approved for Implementation, Verification & Audit  
**Author:** DeepMind Agentic Engineering & GlucoSense Architecture Team  
**Date of Release:** November 2026  

---

## Table of Contents
1. [Executive Summary & Architectural Overview](#1-executive-summary--architectural-overview)
   - 1.1 Mission & System Intent
   - 1.2 Non-SaMD Clinical Safety Boundaries
   - 1.3 High-Level Architectural Pattern
   - 1.4 Subsystem Module Deconstruction (M1–M8)
2. [Process Flowcharts (System Workflows)](#2-process-flowcharts-system-workflows)
   - 2.1 Flowchart 1: End-to-End Offline Training, CV Benchmarking & Platt Calibration
   - 2.2 Flowchart 2: Real-Time Patient Inference, Uncertainty Guardrail & SHAP Explanation
   - 2.3 Flowchart 3: Subgroup Algorithmic Fairness & Disparity Evaluation Flow
3. [Unified Modeling Language (UML) Diagrams](#3-unified-modeling-language-uml-diagrams)
   - 3.1 UML Diagram 1: Comprehensive Class Diagram
   - 3.2 UML Diagram 2: Sequence Diagram — Interactive Patient Inference & Explanation
   - 3.3 UML Diagram 3: Sequence Diagram — 5-Fold Stratified Cross-Validation & Calibration
   - 3.4 UML Diagram 4: State Machine Diagram — Patient Assessment Lifecycle
   - 3.5 UML Diagram 5: Architectural Component & Artifact Coupling Diagram
   - 3.6 UML Diagram 6: System Use Case Diagram
4. [Data Flow Diagrams (DFD)](#4-data-flow-diagrams-dfd)
   - 4.1 DFD Level 0: Context Diagram (External Entities & System Boundary)
   - 4.2 DFD Level 1: Subsystem Decomposition Diagram (Processes 1.0–8.0 & Data Stores D1–D4)
   - 4.3 DFD Level 2: Detailed Process Explosion Diagram (Scoring, Uncertainty, SHAP, Advisory)
5. [Data Dictionary & Interface Specifications](#5-data-dictionary--interface-specifications)
   - 5.1 Patient Input Features & Physiological Plausibility Constraints
   - 5.2 Persistent Storage & Artifact Schemas
   - 5.3 Mathematical Formulations & Algorithmic Definitions
   - 5.4 Algorithmic Fairness Subgroup Specifications
6. [Safety Guardrails, Error Handling & Non-SaMD Compliance](#6-safety-guardrails-error-handling--non-samd-compliance)
   - 6.1 Data Leakage Prevention Guarantees
   - 6.2 Out-of-Distribution & Boundary Detection Logic
   - 6.3 Missing Data Imputation Protocols
7. [Verification, Validation & Traceability Matrix (VTM)](#7-verification-validation--traceability-matrix-vtm)
   - 7.1 Test Traceability Matrix
   - 7.2 Automated Pytest Suite Analysis
8. [Conclusion & Assignment Checklist](#8-conclusion--assignment-checklist)

---

## 1. Executive Summary & Architectural Overview

### 1.1 Mission & System Intent
**GlucoSense-AI** is a robust, transparent, and mathematically calibrated clinical decision-support system designed to predict the probability of type 2 diabetes mellitus in adult patients. Utilizing the benchmark Pima Indians Diabetes dataset (768 patient records across 8 physiological features), the system is built from the ground up to demonstrate **Trustworthy Machine Learning (Trustworthy AI)** principles:
1. **Model-Agnostic Explainability:** Both local (individual patient waterfall) and global (feature-level beeswarm) attributions computed via SHAP (SHapley Additive exPlanations).
2. **Empirical Probability Calibration:** Post-hoc Platt Scaling (sigmoid calibration) fitted via out-of-fold cross-validation to guarantee that predicted risk scores match true empirical probabilities.
3. **Multi-Criteria Uncertainty Guardrails:** Epistemic and aleatoric uncertainty safeguards flagging predictions near the decision threshold ($0.40 \le p \le 0.60$) and physiological out-of-distribution inputs.
4. **Subgroup Algorithmic Fairness:** Demographic parity, True Positive Rate (TPR / Recall), and False Positive Rate (FPR) parity audits across intersectional age and BMI cohorts using `Fairlearn`.
5. **Strict Leakage Prevention:** Preprocessing pipelines encapsulated in Scikit-Learn transformers so imputation statistics and normalization parameters are computed exclusively within training folds.

### 1.2 Non-SaMD Clinical Safety Boundaries
> [!IMPORTANT]
> **Regulatory Boundary Notice:** GlucoSense-AI is explicitly architected as an **educational decision-support aid** and **not** as Software as a Medical Device (SaMD), diagnostic software, or prescription tool under FDA 21 CFR Part 820 or EU MDR 2017/745.
> All risk probabilities, visual explanations, and dietary suggestions must be reviewed by a certified healthcare professional.

### 1.3 High-Level Architectural Pattern
The software adheres to a **Decoupled Pipeline & Interactive Micro-Dashboard Architecture**:
- **Offline ML Engineering Subsystem (`src/`):** Batch-oriented orchestration for data ingestion, zero-to-NaN sanitization, stratified cross-validation across 6 model families, sigmoid calibration fitting, reliability curve visualization, and model serialization.
- **Online Clinical Inference Subsystem (`app/streamlit_app.py`):** Real-time, reactive presentation layer that receives patient biomarkers, executes pipelined transformations, assesses decision boundaries, generates SHAP attribution graphs, checks subgroup disparity metrics, and presents rule-based clinical insights.

### 1.4 Subsystem Module Deconstruction (M1–M8)
| Module ID | Module Name | Source File | Primary Responsibility |
|---|---|---|---|
| **M1** | Data Preprocessing & Pipeline | `src/preprocess.py` | Sanitizes zero-as-missing values, fits median imputation, standardizes features, and builds leakage-free `sklearn.pipeline.Pipeline`. |
| **M2** | Cross-Validation & Benchmarking | `src/train.py` | Performs 5-fold stratified CV across 6 classifier families, benchmarks ROC-AUC/F1, and identifies optimal candidate model. |
| **M3** | Calibration & Evaluation | `src/calibrate.py`, `src/evaluate.py` | Implements Platt sigmoid scaling via `CalibratedClassifierCV`, computes Brier score loss, and generates reliability diagrams. |
| **M4** | Uncertainty & Safety Guardrail | `src/uncertainty.py` | Detects borderline risks ($0.40 \le p \le 0.60$) and physiologically implausible inputs against training distribution bounds. |
| **M5** | Explainability Engine | `src/explain.py` | Instantiates model-agnostic SHAP Kernel/Permutation explainers, computes local Shapley values, and renders waterfall figures. |
| **M6** | Fairness & Parity Auditor | `src/fairness.py` | Bins patients into Age and BMI groups, generates `Fairlearn` MetricFrames, and computes max-min disparity metrics. |
| **M7** | Clinical Advisory Engine | `src/advice.py` | Evaluates clinical vitals against clinical thresholds and generates risk-stratified dietary and lifestyle recommendations. |
| **M8** | Decision-Support UI | `app/streamlit_app.py` | Interactive multi-tab Streamlit dashboard integrating caching, model inference, explanations, vitals assessment, and audits. |

---

## 2. Process Flowcharts (System Workflows)

### 2.1 Flowchart 1: End-to-End Offline Training, CV Benchmarking & Platt Calibration
This flowchart describes the algorithmic training pipeline orchestrated by `src/train.py`, highlighting the leakage-free preprocessing pipeline, 5-fold cross-validation benchmarking across six classifier families, sigmoid calibration fitting, and serialization of model artifacts.

```mermaid
flowchart TD
    Start(["Start Offline Training (src/train.py)"]) --> LoadData["Load Raw Tabular Data: data/diabetes.csv (768 rows, 9 cols)"]
    
    LoadData --> StratSplit["Stratified Train/Test Split (80% Train: 614 rows / 20% Test: 154 rows)<br/>Preserves Outcome Ratio (34.9% positive), Seed=42"]
    
    StratSplit --> HoldOut["Quarantine Held-Out Test Set (models/test.csv)<br/>Protected from all hyperparameter tuning & training"]
    StratSplit --> TrainSplit["Isolate Training Set (models/train.csv: 614 rows)"]
    
    TrainSplit --> DefineModels["Instantiate 6 Classifier Architectures:<br/>1. Logistic Regression (max_iter=1000)<br/>2. Decision Tree (max_depth=5)<br/>3. Random Forest (n=300, min_samples_leaf=3)<br/>4. SVM-RBF (probability=True)<br/>5. KNN (k=15)<br/>6. Gaussian Naive Bayes"]
    
    DefineModels --> KFoldSetup["Initialize 5-Fold Stratified K-Fold CV (shuffle=True, random_state=42)"]
    
    KFoldSetup --> CVLoop{"Iterate Model in Models"}
    
    CVLoop --> AssemblePipe["Construct sklearn Pipeline:<br/>1. zero_to_nan (Glucose, BP, Skin, Insulin, BMI)<br/>2. SimpleImputer (median strategy)<br/>3. StandardScaler()<br/>4. Estimator"]
    
    AssemblePipe --> RunCV["Execute cross_validate() across 5 Folds<br/>Compute: Accuracy, Precision, Recall, F1, ROC-AUC"]
    
    RunCV --> CollectMetrics["Compute Mean and Standard Deviation per Metric"]
    CollectMetrics --> CVLoop
    
    CVLoop -- "All 6 Models Benchmarked" --> SelectBest["Rank Models by Mean ROC-AUC<br/>Select Top Model: Logistic Regression (Mean AUC ~0.843)"]
    
    SelectBest --> SaveCVResults["Persist Benchmark Report: reports/cv_results.csv"]
    
    SelectBest --> TrainBase["Fit Uncalibrated Pipeline on Full 614-row Training Set"]
    SelectBest --> TrainCalibrated["Fit CalibratedClassifierCV (method='sigmoid', cv=5)<br/>Fitting Calibrator strictly on Out-of-Fold predictions"]
    
    TrainCalibrated --> UnquarantineTest["Unquarantine 154-row Test Set"]
    TrainBase --> UnquarantineTest
    
    UnquarantineTest --> EvalBoth["Compute Metrics for Uncalibrated & Calibrated Models:<br/>Accuracy, Precision, Recall, F1, ROC-AUC, Brier Score, Confusion Matrix"]
    
    EvalBoth --> GenPlots["Generate Diagnostic Visualizations & Metrics:<br/>1. reports/reliability.png (Quantile Calibration Curves)<br/>2. reports/metrics.json"]
    
    GenPlots --> SerializeArtifacts["Persist Serialized Production Artifacts:<br/>- models/model.joblib<br/>- models/train.csv<br/>- models/test.csv"]
    
    SerializeArtifacts --> EndTrain(["Training Pipeline Completed Successfully"])
```

---

### 2.2 Flowchart 2: Real-Time Patient Inference, Uncertainty Guardrail & SHAP Explanation
This flowchart details the inference, guardrail validation, explainability attribution, and advice dispatch logic running inside `app/streamlit_app.py`.

```mermaid
flowchart TD
    UIStart(["User Launches Streamlit Dashboard"]) --> LoadCache["Load Cached Model Assets (@st.cache_resource):<br/>- models/model.joblib<br/>- models/train.csv<br/>- Background SHAP Explainer"]
    
    LoadCache --> DisplayDisclaimer["Render Regulatory Non-SaMD Clinical Disclaimer Banner"]
    DisplayDisclaimer --> CaptureInputs["Capture Sidebar Patient Feature Inputs:<br/>Pregnancies, Glucose, BloodPressure, SkinThickness,<br/>Insulin, BMI, DiabetesPedigreeFunction, Age"]
    
    CaptureInputs --> AssembleDataFrame["Construct 1-row Pandas DataFrame X[FEATURES]"]
    
    AssembleDataFrame --> ModelPredict["Execute model.predict_proba(X) via Calibrated Pipeline:<br/>Step 1: Replace 0 with NaN in zero-sensitive columns<br/>Step 2: Median Impute missing values using train medians<br/>Step 3: Standardize features using train mean and variance<br/>Step 4: Logistic Regression Logit + Sigmoid Platt Scaling"]
    
    ModelPredict --> ExtractProb["Extract Calibrated Diabetes Risk Probability: p = proba[0, 1]"]
    
    ExtractProb --> AssessUncertainty["Call assess_uncertainty(p, row, low=0.40, high=0.60)"]
    
    AssessUncertainty --> CheckBoundary{"Is 0.40 <= p <= 0.60?"}
    CheckBoundary -- Yes --> FlagBoundary["Append Reason: Risk is near decision boundary (40%-60%)"]
    CheckBoundary -- No --> CheckPlausible
    
    FlagBoundary --> CheckPlausible{"Are all features within<br/>PLAUSIBLE clinical ranges?"}
    CheckPlausible -- No --> FlagRange["Append Reason: Feature value outside training distribution"]
    CheckPlausible -- Yes --> CalcConfidence["Compute Confidence Score: confidence = |p - 0.5| * 2"]
    FlagRange --> CalcConfidence
    
    CalcConfidence --> UncertaintyBranch{"Is uncertain == True?"}
    UncertaintyBranch -- Yes --> RenderWarning["Display Warning Alert with Specific Clinical Reasons<br/>Recommend Formal Physician Screening"]
    UncertaintyBranch -- No --> RenderConfidence["Display High Confidence Risk Badge"]
    
    RenderWarning --> TriggerSHAP["Execute explain(explainer, X)"]
    RenderConfidence --> TriggerSHAP
    
    TriggerSHAP --> ComputeLocalShap["Compute Local Additive Shapley Feature Attributions"]
    ComputeLocalShap --> RenderWaterfall["Generate & Display Matplotlib SHAP Waterfall Plot<br/>(Red = Increases Risk, Blue = Lowers Risk)"]
    
    RenderWaterfall --> EvalAdvice["Execute assess(row) and suggestions(row, p)"]
    EvalAdvice --> RenderTabs["Render Multi-Tab Views:<br/>- Tab 1: Risk Metric, Uncertainty Status & Waterfall Plot<br/>- Tab 2: Clinical Vitals Triage & Risk-Tailored Diet/Lifestyle<br/>- Tab 3: Fairlearn Subgroup Disparities (Age & BMI)<br/>- Tab 4: Reliability Curves, Brier Scores & CV Comparisons"]
    
    RenderTabs --> UIEnd(["Awaiting Next Clinician Parameter Modification"])
```

---

### 2.3 Flowchart 3: Subgroup Algorithmic Fairness & Disparity Evaluation Flow
This flowchart details the execution of `src/fairness.py` to evaluate demographic parity and equalized opportunity across intersecting patient groups.

```mermaid
flowchart TD
    FairStart(["Initialize Fairness Audit (src/fairness.py)"]) --> IngestTestData["Load Quarantined Test Dataset (models/test.csv)<br/>Extract True Outcome y_true and Features X"]
    
    IngestTestData --> PredictTest["Compute Binary Predictions y_pred using model (threshold=0.5)"]
    
    PredictTest --> DefineGroups["Construct Sensitive Feature Groupings:<br/>1. Age Bands: 21-30, 31-45, 46+<br/>2. BMI Categories: Normal (<25), Overweight (25-30), Obese (30+)"]
    
    DefineGroups --> SetupMetricFrame["Initialize Fairlearn MetricFrame with Evaluators:<br/>- Accuracy: accuracy_score<br/>- Recall / Sensitivity: true_positive_rate<br/>- False Positive Rate: false_positive_rate<br/>- Selection Rate: selection_rate"]
    
    SetupMetricFrame --> ComputeByGroup["Calculate Metrics for each Subgroup cohort<br/>Insert cohort sample sizes (n)"]
    
    ComputeByGroup --> ComputeDisparities["Calculate Max-Min Disparity Gap:<br/>Gap = max(subgroup_metric) - min(subgroup_metric)"]
    
    ComputeDisparities --> FormatReport["Assemble Fairness Dictionary:<br/>{'Age band': (DataFrame, GapSeries), 'BMI category': (DataFrame, GapSeries)}"]
    
    FormatReport --> RenderDashboard["Streamlit Tab 3: Render Subgroup Tables & Disparity Gaps"]
    RenderDashboard --> FairEnd(["Fairness Audit Completed"])
```

---

## 3. Unified Modeling Language (UML) Diagrams

### 3.1 UML Diagram 1: Comprehensive Class Diagram
The class diagram captures the object-oriented structure, Scikit-Learn pipeline encapsulation, data models, and functional boundaries.

```mermaid
classDiagram
    direction TB

    class PreprocessConfig {
        +List~str~ FEATURES
        +str TARGET
        +List~str~ ZERO_IS_MISSING
        +int RANDOM_STATE
        +Path DATA_PATH
        +load_data(Path path) DataFrame
        +split_data(DataFrame df, float test_size) Tuple~DataFrame, DataFrame, Series, Series~
        +zero_to_nan(DataFrame X) DataFrame
        +build_pipeline(BaseEstimator model) Pipeline
    }

    class Pipeline {
        +List~Tuple~ steps
        +fit(DataFrame X, Series y) Pipeline
        +predict(DataFrame X) ndarray
        +predict_proba(DataFrame X) ndarray
        +named_steps dict
    }

    class CalibratedClassifierCV {
        +BaseEstimator estimator
        +str method
        +int cv
        +fit(DataFrame X, Series y) CalibratedClassifierCV
        +predict(DataFrame X) ndarray
        +predict_proba(DataFrame X) ndarray
    }

    class Uncertainty {
        +bool uncertain
        +List~str~ reasons
        +float confidence
    }

    class UncertaintyEngine {
        +dict PLAUSIBLE
        +assess_uncertainty(float proba, dict row, float low, float high) Uncertainty
    }

    class ExplainEngine {
        +make_explainer(CalibratedClassifierCV model, DataFrame X_background, int n_background) Explainer
        +explain(Explainer explainer, DataFrame X) Explanation
        +global_importance(Explanation explanation) Series
        +waterfall_figure(ExplanationRow explanation_row) Figure
        +summary_plot(Explanation explanation, Path path) void
    }

    class FairnessEngine {
        +age_band(Series age) Series
        +bmi_category(Series bmi) Series
        +fairness_report(ndarray y_true, ndarray y_pred, DataFrame X) dict
    }

    class AdviceEngine {
        +str DISCLAIMER
        +assess(dict row) List~Tuple~str, str, str~~
        +suggestions(dict row, float risk) dict
    }

    class StreamlitApp {
        +Path ROOT
        +load() Tuple~CalibratedClassifierCV, DataFrame, DataFrame, Explainer~
        +main() void
    }

    class EvaluationMetrics {
        +classification_metrics(ndarray y_true, ndarray proba, float threshold) dict
        +reliability_plot(ndarray y_true, ndarray p_before, ndarray p_after, Path path, int bins) void
    }

    %% Class Relationships
    PreprocessConfig ..> Pipeline : constructs
    CalibratedClassifierCV o-- Pipeline : wraps & calibrates
    StreamlitApp ..> CalibratedClassifierCV : loads & queries
    StreamlitApp ..> UncertaintyEngine : invokes
    UncertaintyEngine ..> Uncertainty : instantiates
    StreamlitApp ..> ExplainEngine : invokes
    StreamlitApp ..> FairnessEngine : invokes
    StreamlitApp ..> AdviceEngine : invokes
    StreamlitApp ..> EvaluationMetrics : reads outputs
```

---

### 3.2 UML Diagram 2: Sequence Diagram — Interactive Patient Inference & Explanation
This sequence diagram shows the chronological message exchange when a clinician adjusts patient parameters in the dashboard.

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Clinician / End-User
    participant UI as Streamlit Web App (streamlit_app.py)
    participant Cache as Resource Cache (@st.cache_resource)
    participant Pipe as Calibrated Pipeline (model.joblib)
    participant Unc as Uncertainty Module (src/uncertainty.py)
    participant SHAP as Explainer Engine (src/explain.py)
    participant Adv as Advisory Module (src/advice.py)

    Clinician->>UI: Adjusts patient vitals (Glucose=145, BMI=32.4, Age=48...)
    activate UI
    
    UI->>Cache: Request loaded model, train data, and SHAP explainer
    activate Cache
    Cache-->>UI: Return (CalibratedClassifierCV, train_df, test_df, explainer)
    deactivate Cache

    UI->>UI: Construct 1-row DataFrame X[FEATURES]
    
    UI->>Pipe: predict_proba(X)
    activate Pipe
    Note over Pipe: zero_to_nan -> SimpleImputer(median) -> StandardScaler -> LogisticRegression -> Sigmoid
    Pipe-->>UI: Return predicted risk probability matrix [[1-p, p]]
    deactivate Pipe

    UI->>Unc: assess_uncertainty(p, row, low=0.40, high=0.60)
    activate Unc
    Note over Unc: Check boundary (0.4-0.6) and check PLAUSIBLE bounds
    Unc-->>UI: Return Uncertainty(uncertain, reasons, confidence)
    deactivate Unc

    UI->>SHAP: explain(explainer, X)
    activate SHAP
    Note over SHAP: Compute Shapley values against 100-sample background
    SHAP-->>UI: Return Explanation object
    deactivate SHAP

    UI->>SHAP: waterfall_figure(explanation[0])
    activate SHAP
    SHAP-->>UI: Return matplotlib Figure
    deactivate SHAP

    UI->>Adv: assess(row)
    activate Adv
    Adv-->>UI: Return list of (feature, status, clinical_note)
    deactivate Adv

    UI->>Adv: suggestions(row, p)
    activate Adv
    Adv-->>UI: Return dict(diet, lifestyle, disclaimer)
    deactivate Adv

    alt If Uncertainty is True
        UI-->>Clinician: Render Warning Alert with Reasons + Low Confidence
    else If Uncertainty is False
        UI-->>Clinician: Render High Confidence Risk Level
    end

    UI-->>Clinician: Display Waterfall Plot, Biomarker Cards & Diet Recommendations
    deactivate UI
```

---

### 3.3 UML Diagram 3: Sequence Diagram — 5-Fold Stratified Cross-Validation & Calibration
This sequence diagram shows the offline model benchmarking and calibration process executed by `src/train.py`.

```mermaid
sequenceDiagram
    autonumber
    actor Engineer as ML Engineer
    participant TrainScript as Training Orchestrator (src/train.py)
    participant Preproc as Preprocess Module (src/preprocess.py)
    participant CVRunner as Model Cross-Validator
    participant Calibrator as Sigmoid Calibrator (src/calibrate.py)
    participant Evaluator as Evaluation Module (src/evaluate.py)
    participant Storage as File Storage (models/ & reports/)

    Engineer->>TrainScript: Execute python -m src.train
    activate TrainScript
    
    TrainScript->>Preproc: load_data()
    activate Preproc
    Preproc-->>TrainScript: Return raw DataFrame (768 rows)
    deactivate Preproc

    TrainScript->>Preproc: split_data(df, test_size=0.2)
    activate Preproc
    Note over Preproc: Stratified split: 614 train, 154 test
    Preproc-->>TrainScript: Return (X_train, X_test, y_train, y_test)
    deactivate Preproc

    loop For each of 6 Candidate Models
        TrainScript->>Preproc: build_pipeline(model)
        activate Preproc
        Preproc-->>TrainScript: Return un-fitted Pipeline
        deactivate Preproc
        
        TrainScript->>CVRunner: cross_validate(pipeline, X_train, y_train, cv=5)
        activate CVRunner
        Note over CVRunner: 5-fold out-of-fold evaluation for Accuracy, F1, ROC-AUC
        CVRunner-->>TrainScript: Return CV fold scores
        deactivate CVRunner
    end

    TrainScript->>Storage: Persist reports/cv_results.csv
    
    Note over TrainScript: Select Best Model by Mean ROC-AUC (Logistic Regression: 0.843)
    
    TrainScript->>Calibrator: calibrate(pipeline, X_train, y_train, method="sigmoid", cv=5)
    activate Calibrator
    Note over Calibrator: Fits Platt calibrator on 5 out-of-fold predictions
    Calibrator-->>TrainScript: Return CalibratedClassifierCV
    deactivate Calibrator

    TrainScript->>Evaluator: classification_metrics(y_test, p_raw)
    activate Evaluator
    Evaluator-->>TrainScript: Return metrics_uncalibrated
    deactivate Evaluator

    TrainScript->>Evaluator: classification_metrics(y_test, p_calibrated)
    activate Evaluator
    Evaluator-->>TrainScript: Return metrics_calibrated
    deactivate Evaluator

    TrainScript->>Calibrator: reliability_plot(y_test, p_raw, p_calibrated, path)
    activate Calibrator
    Calibrator->>Storage: Save reports/reliability.png
    deactivate Calibrator

    TrainScript->>Storage: Save models/model.joblib, train.csv, test.csv, metrics.json
    
    TrainScript-->>Engineer: Training, Calibration & Verification Finished
    deactivate TrainScript
```

---

### 3.4 UML Diagram 4: State Machine Diagram — Patient Assessment Lifecycle
This state diagram models the state transitions of a patient assessment session from initial input to alert presentation.

```mermaid
stateDiagram-v2
    [*] --> Standby : Application Initialized
    
    Standby --> Ingestion : User Modifies Feature Inputs
    
    state Ingestion {
        [*] --> ParameterCapture
        ParameterCapture --> RangeCheck
        RangeCheck --> PhysiologicalAnomaly : Any v not in PLAUSIBLE[f]
        RangeCheck --> InDistribution : All v within PLAUSIBLE[f]
    }

    Ingestion --> PipelinedInference : Data Validated & Formatted
    
    state PipelinedInference {
        [*] --> ZeroImputation : Replace 0 with NaN & Medians
        ZeroImputation --> Standardization : Normalize (z-score)
        Standardization --> LogitCalculation : Compute Base Logit
        LogitCalculation --> SigmoidPlattScaling : Map Logit to Calibrated Probability p
    }

    PipelinedInference --> UncertaintyEvaluation : Probability p Calculated
    
    state UncertaintyEvaluation {
        [*] --> DecisionBoundaryCheck
        DecisionBoundaryCheck --> BorderlineRisk : 0.40 <= p <= 0.60
        DecisionBoundaryCheck --> DecisiveRisk : p < 0.40 OR p > 0.60
    }

    UncertaintyEvaluation --> AlertState : Flagged Borderline OR Anomaly
    UncertaintyEvaluation --> ConfidentState : Decisive Risk AND InDistribution

    state AlertState {
        FlagReasons --> RequireClinicalFollowup : Highlight Caution
    }

    state ConfidentState {
        HighRisk : Predicted Risk p >= 0.50
        LowRisk : Predicted Risk p < 0.50
    }

    AlertState --> ExplainabilityDispatch : Uncertainty Recorded
    ConfidentState --> ExplainabilityDispatch : Confidence Formatted

    state ExplainabilityDispatch {
        ComputeShapleyValues --> GenerateWaterfall : Render Red/Blue Bars
    }

    ExplainabilityDispatch --> AdvisorySynthesis : Explanation Ready

    state AdvisorySynthesis {
        EvaluateVitals --> GenerateDietPlan : Vitals & Risk Rules
    }

    AdvisorySynthesis --> RenderingComplete : Dashboard UI Updated
    RenderingComplete --> Standby : Awaiting Next Input Modification
```

---

### 3.5 UML Diagram 5: Architectural Component & Artifact Coupling Diagram
This component diagram displays the architectural components, provided/required interfaces, and physical serialized artifacts.

```mermaid
flowchart TD
    subgraph UI_Layer ["Presentation Subsystem (Streamlit)"]
        UIComp["app/streamlit_app.py<br/>(Smart Health Dashboard)"]
    end

    subgraph Core_Services ["Application & Decision Logic Subsystems"]
        UncComp["src/uncertainty.py<br/>(Uncertainty Engine)"]
        ShapComp["src/explain.py<br/>(Explainability Engine)"]
        FairComp["src/fairness.py<br/>(Fairness Auditor)"]
        AdvComp["src/advice.py<br/>(Advisory Engine)"]
    end

    subgraph ML_Pipeline ["Machine Learning Core Subsystem"]
        PreprocComp["src/preprocess.py<br/>(Data Pipeline)"]
        TrainComp["src/train.py<br/>(CV Benchmarking)"]
        CalibComp["src/calibrate.py<br/>(Sigmoid Calibrator)"]
        EvalComp["src/evaluate.py<br/>(Metrics Evaluator)"]
    end

    subgraph Data_Artifacts ["Persistent Artifact Storage"]
        RawData[("data/diabetes.csv")]
        ModelJoblib[("models/model.joblib")]
        TrainCSV[("models/train.csv")]
        TestCSV[("models/test.csv")]
        MetricsJSON[("reports/metrics.json")]
        ReliabPlot[("reports/reliability.png")]
        CVTable[("reports/cv_results.csv")]
    end

    %% Wiring
    RawData --> PreprocComp
    PreprocComp --> TrainComp
    TrainComp --> CalibComp
    CalibComp --> EvalComp
    
    TrainComp -.-> ModelJoblib
    TrainComp -.-> TrainCSV
    TrainComp -.-> TestCSV
    TrainComp -.-> CVTable
    EvalComp -.-> MetricsJSON
    CalibComp -.-> ReliabPlot

    UIComp --> ModelJoblib
    UIComp --> TrainCSV
    UIComp --> TestCSV
    UIComp --> MetricsJSON

    UIComp --> UncComp
    UIComp --> ShapComp
    UIComp --> FairComp
    UIComp --> AdvComp
```

---

### 3.6 UML Diagram 6: System Use Case Diagram
This diagram outlines the primary actors and their interactions with the GlucoSense-AI system.

```mermaid
flowchart LR
    Clinician(("Clinician / Health Provider"))
    Auditor(("ML Auditor / Researcher"))

    subgraph SystemBoundary ["GlucoSense-AI System Boundary"]
        UC1(["UC-01: Input Patient Vitals & Demographics"])
        UC2(["UC-02: Predict Calibrated Diabetes Risk Probability"])
        UC3(["UC-03: Assess Epistemic & Boundary Uncertainty"])
        UC4(["UC-04: Generate Local Patient SHAP Waterfall Explanation"])
        UC5(["UC-05: Receive Rule-Based Dietary & Lifestyle Suggestions"])
        UC6(["UC-06: Audit Demographic & BMI Subgroup Disparities"])
        UC7(["UC-07: Inspect Model CV Benchmarks & Reliability Curves"])
        UC8(["UC-08: Execute Offline Leakage-Free Training & Calibration"])
    end

    Clinician --> UC1
    Clinician --> UC2
    Clinician --> UC3
    Clinician --> UC4
    Clinician --> UC5

    Auditor --> UC6
    Auditor --> UC7
    Auditor --> UC8
```

---

## 4. Data Flow Diagrams (DFD)

### 4.1 DFD Level 0: Context Diagram
The Level-0 Context Diagram establishes the operational system boundaries, external interacting agents, and primary data streams.

```mermaid
flowchart LR
    Clinician["Clinician / Healthcare Provider"]
    DatasetSource["Raw Clinical Repository<br/>(Pima Indians Diabetes)"]
    System[["0.0<br/>GlucoSense-AI Decision Support System"]]
    ReportsStore[("FileSystem Storage<br/>(models/ & reports/)")]
    Auditor["ML Auditor / Bio-statistician"]

    DatasetSource -->|"Raw CSV Records (768 rows)"| System
    Clinician -->|"Patient Vitals (Glucose, BP, BMI, Age...)"| System

    System -->|"Calibrated Risk Score & Confidence Index"| Clinician
    System -->|"Local SHAP Waterfall Attribution Plot"| Clinician
    System -->|"Rule-based Vitals Triage & Diet Suggestions"| Clinician

    System -->|"Serialized Model Pipeline (model.joblib)"| ReportsStore
    System -->|"Benchmark Metrics & Reliability Plots"| ReportsStore

    System -->|"Subgroup Parity & Fairness Gaps (Fairlearn)"| Auditor
    System -->|"Cross-Validation Performance Tables"| Auditor
```

---

### 4.2 DFD Level 1: Subsystem Decomposition Diagram
The Level-1 DFD breaks down GlucoSense-AI into its core functional sub-processes, primary data stores, and inter-process data transformations.

```mermaid
flowchart TD
    %% External Entities
    User["Clinician / Healthcare Provider"]
    Auditor["Auditor / Bio-statistician"]
    
    %% Data Stores
    D1[("D1: Raw Dataset<br/>(data/diabetes.csv)")]
    D2[("D2: Preprocessed Splits<br/>(train.csv / test.csv)")]
    D3[("D3: Serialized Model<br/>(models/model.joblib)")]
    D4[("D4: Performance & Audits<br/>(metrics.json, cv_results.csv)")]

    %% Processes
    P1["1.0<br/>Ingestion & Leakage-Free Splitting"]
    P2["2.0<br/>Stratified CV Model Benchmarking"]
    P3["3.0<br/>Post-hoc Platt Calibration"]
    P4["4.0<br/>Real-Time Pipeline Scoring"]
    P5["5.0<br/>Uncertainty & Boundary Triage"]
    P6["6.0<br/>Local & Global Explainability (SHAP)"]
    P7["7.0<br/>Subgroup Fairness Auditing"]
    P8["8.0<br/>Clinical Assessment & Advice Engine"]

    %% Offline Training Flows
    D1 -->|"Raw tabular data"| P1
    P1 -->|"Stratified 80% train split (614 rows)"| D2
    P1 -->|"Quarantined 20% test split (154 rows)"| D2

    D2 -->|"Train folds"| P2
    P2 -->|"Cross-validation metrics across 6 models"| D4
    P2 -->|"Best candidate model"| P3
    D2 -->|"Train folds for out-of-fold calibration"| P3
    P3 -->|"Calibrated model pipeline"| D3
    D2 -->|"Quarantined test split"| P3
    P3 -->|"Reliability curves & test metrics"| D4

    %% Real-time Inference Flows
    User -->|"Patient feature vector"| P4
    D3 -->|"Trained CalibratedClassifierCV"| P4
    P4 -->|"Calibrated probability (p)"| P5
    User -->|"Raw feature dictionary"| P5
    
    P5 -->|"Uncertainty status & confidence score"| User
    
    P4 -->|"Patient feature DataFrame"| P6
    D2 -->|"Background train sample (n=100)"| P6
    D3 -->|"Model predict_proba function"| P6
    P6 -->|"SHAP values & waterfall plot"| User

    D2 -->|"Test dataset with true labels"| P7
    D3 -->|"Model predictions on test set"| P7
    P7 -->|"Fairlearn demographic parity & recall gaps"| Auditor

    User -->|"Patient feature dictionary"| P8
    P4 -->|"Risk probability (p)"| P8
    P8 -->|"Tailored diet and lifestyle guidance"| User
```

---

### 4.3 DFD Level 2: Detailed Process Explosion Diagram (Scoring, Uncertainty, SHAP, Advisory)
This diagram provides a micro-level view of how raw patient features pass through the Scikit-Learn transformers, calibration mapping, safety guardrails, SHAP attribution, and advisory synthesis.

```mermaid
flowchart TD
    %% Inputs
    InRow["Patient Feature Vector [x1...x8]"]
    ModelStore[("D3: models/model.joblib")]
    BgStore[("D2: models/train.csv (Background Sample)")]

    %% Sub-processes
    subgraph P4_Details ["4.0 Pipelined Scoring Engine"]
        P4_1["4.1 Zero-to-NaN Replacement<br/>(Glucose, BP, Skin, Insulin, BMI)"]
        P4_2["4.2 SimpleImputer<br/>(Median imputation from train set)"]
        P4_3["4.3 StandardScaler<br/>(Normalize features z = (x - mu) / sigma)"]
        P4_4["4.4 Logistic Regression Logit Calculation<br/>z = w^T x + b"]
        P4_5["4.5 Sigmoid Platt Calibrator Mapping<br/>p = 1 / (1 + exp(A*z + B))"]
    end

    subgraph P5_Details ["5.0 Multi-Criteria Uncertainty Guardrail"]
        P5_1["5.1 Decision Boundary Proximity Check<br/>(0.40 <= p <= 0.60)"]
        P5_2["5.2 Physiological Plausibility Range Audit<br/>(Checks against PLAUSIBLE dictionary)"]
        P5_3["5.3 Confidence Score Calculation<br/>confidence = |p - 0.5| * 2"]
    end

    subgraph P6_Details ["6.0 SHAP Attribution Engine"]
        P6_1["6.1 Background Sampling (100 rows)"]
        P6_2["6.2 Model-Agnostic Kernel/Permutation Explainer"]
        P6_3["6.3 Waterfall Plot Generation"]
    end

    subgraph P8_Details ["8.0 Clinical Decision & Advisory Engine"]
        P8_1["8.1 Vitals Threshold Evaluation<br/>(Fasting Glucose, Diastolic BP, BMI, Age)"]
        P8_2["8.2 Risk-Stratified Lifestyle Synthesis"]
        P8_3["8.3 Non-SaMD Disclaimer Attachment"]
    end

    %% Wiring
    InRow --> P4_1
    P4_1 --> P4_2 --> P4_3 --> P4_4 --> P4_5
    ModelStore --> P4_4
    ModelStore --> P4_5

    P4_5 -->|"Calibrated p"| P5_1
    InRow --> P5_2
    P5_1 --> P5_3
    P5_2 --> P5_3

    InRow --> P6_2
    P4_5 --> P6_2
    BgStore --> P6_1 --> P6_2 --> P6_3

    InRow --> P8_1
    P4_5 --> P8_2
    P8_1 --> P8_2 --> P8_3

    %% Outputs
    P5_3 --> OutUnc["Uncertainty Status, Reasons & Confidence"]
    P6_3 --> OutShap["Visual SHAP Attribution Plot"]
    P8_3 --> OutAdv["Rule-based Clinical Guidance"]
```

---

## 5. Data Dictionary & Interface Specifications

### 5.1 Patient Input Features & Physiological Plausibility Constraints
All 8 features required by the system, their clinical definitions, data types, default ranges in the UI, and the plausibility boundaries defined in `src/uncertainty.py`:

| Feature Name | Clinical Description | Data Type | Physical Units | UI Default / Step | Plausible Range (`PLAUSIBLE`) | Zero Semantics |
|---|---|---|---|---|---|---|
| `Pregnancies` | Number of times pregnant | Integer | Count | 2 (0–20) | $[0, 20]$ | Valid physiological zero |
| `Glucose` | Plasma glucose concentration (2h OGTT) | Integer | mg/dL | 120 (0–300) | $[40, 300]$ | **Missing value** $\rightarrow$ Imputed |
| `BloodPressure` | Diastolic blood pressure | Integer | mm Hg | 70 (0–140) | $[30, 140]$ | **Missing value** $\rightarrow$ Imputed |
| `SkinThickness` | Triceps skin fold thickness | Integer | mm | 20 (0–100) | $[5, 100]$ | **Missing value** $\rightarrow$ Imputed |
| `Insulin` | 2-Hour serum insulin | Integer | µU/mL | 0 (0–900) | $[10, 900]$ | **Missing value** $\rightarrow$ Imputed |
| `BMI` | Body mass index ($\text{kg}/\text{m}^2$) | Float | $\text{kg}/\text{m}^2$ | 28.0 (0.0–70.0) | $[12.0, 70.0]$ | **Missing value** $\rightarrow$ Imputed |
| `DiabetesPedigreeFunction` | Genetic risk pedigree score | Float | Score | 0.40 (0.0–2.5) | $[0.05, 2.50]$ | Valid non-zero decimal |
| `Age` | Patient age in years | Integer | Years | 35 (18–100) | $[18, 100]$ | Valid integer |

---

### 5.2 Persistent Storage & Artifact Schemas

#### 1. `models/model.joblib`
- **Format:** Serialized Python binary (via `joblib`).
- **Encapsulated Object:** `sklearn.calibration.CalibratedClassifierCV`.
- **Inner Estimator:** `sklearn.pipeline.Pipeline` with stages:
  1. `zero_to_nan`: `FunctionTransformer(zero_to_nan)`
  2. `impute`: `SimpleImputer(strategy='median')`
  3. `scale`: `StandardScaler()`
  4. `model`: `LogisticRegression(max_iter=1000)`

#### 2. `reports/metrics.json`
- **Format:** JSON object.
- **Fields:**
  - `best_model`: String (e.g. `"Logistic Regression"`).
  - `n_train`: Integer ($614$).
  - `n_test`: Integer ($154$).
  - `test_uncalibrated`: Metric dictionary (Accuracy, Precision, Recall, F1, ROC-AUC, Brier, Confusion Matrix).
  - `test_calibrated`: Metric dictionary (Accuracy, Precision, Recall, F1, ROC-AUC, Brier, Confusion Matrix).

#### 3. `reports/cv_results.csv`
- **Format:** Comma-Separated Values.
- **Columns:** `model`, `accuracy_mean`, `accuracy_std`, `precision_mean`, `precision_std`, `recall_mean`, `recall_std`, `f1_mean`, `f1_std`, `roc_auc_mean`, `roc_auc_std`.

---

### 5.3 Mathematical Formulations & Algorithmic Definitions

#### 1. Platt Sigmoid Probability Calibration
Standard classifiers output decision scores or uncalibrated probabilities $f(x)$. The calibrated probability $P(Y=1 \mid x)$ is modeled using a logistic sigmoid transformation:
$$P(Y=1 \mid x) = \frac{1}{1 + \exp(A \cdot f(x) + B)}$$
where parameters $A$ and $B$ are estimated via maximum likelihood estimation over out-of-fold validation splits inside `CalibratedClassifierCV(cv=5)`.

#### 2. Brier Score Loss (Calibration Goodness-of-Fit)
The Brier score measures the mean squared error between predicted probabilities $p_i$ and true binary outcomes $y_i \in \{0, 1\}$:
$$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
A lower Brier score indicates superior calibration and predictive accuracy.

#### 3. Epistemic Uncertainty & Confidence Score
Confidence is modeled as the normalized distance from the maximum-entropy decision boundary ($p = 0.5$):
$$\text{Confidence} = 2 \cdot |p - 0.5| \quad \in [0, 1]$$
- If $0.40 \le p \le 0.60$, then $\text{Confidence} \le 0.20$, which flags the prediction as **Borderline Risk**.
- If any input feature $x_j \notin [\text{low}_j, \text{high}_j]$ (where $x_j \ne 0$), an **Out-of-Distribution Alert** is flagged.

#### 4. Additive Feature Attribution (SHAP)
For an input feature vector $x$, the calibrated probability output $f(x)$ is decomposed additively into feature-level Shapley contributions:
$$f(x) = \phi_0 + \sum_{j=1}^M \phi_j(x)$$
where $\phi_0 = \mathbb{E}[f(X)]$ represents the expected baseline risk across the training background ($n=100$), and $\phi_j(x)$ represents the marginal additive impact of feature $j$.

---

### 5.4 Algorithmic Fairness Subgroup Specifications (`src/fairness.py`)
Because the Pima Indians dataset only contains female patients aged $\ge 21$, algorithmic fairness is evaluated across demographic and physiological strata:
- **Age Bands:**
  - Young Adult: $21 \le \text{Age} \le 30$
  - Middle-Aged: $31 \le \text{Age} \le 45$
  - Senior: $\text{Age} \ge 46$
- **BMI Categories:**
  - Normal Weight: $\text{BMI} < 25.0$
  - Overweight: $25.0 \le \text{BMI} < 30.0$
  - Obese: $\text{BMI} \ge 30.0$
- **Monitored Fairness Metrics:**
  - Accuracy: $\frac{TP + TN}{TP + TN + FP + FN}$
  - True Positive Rate (Recall / Sensitivity): $\frac{TP}{TP + FN}$
  - False Positive Rate: $\frac{FP}{FP + TN}$
  - Selection Rate: $\frac{TP + FP}{N}$
  - Disparity Metric: $\text{Difference} = \max_{\text{group}}(M) - \min_{\text{group}}(M)$

---

## 6. Safety Guardrails, Error Handling & Non-SaMD Compliance

### 6.1 Data Leakage Prevention Guarantees
- **The Invariant:** Preprocessing statistics (specifically feature medians for zero-imputation and means/standard deviations for scaling) must **never** be computed across the whole dataset before splitting.
- **Enforcement:** `src/preprocess.py` wraps `zero_to_nan`, `SimpleImputer(strategy="median")`, and `StandardScaler` inside a single `sklearn.pipeline.Pipeline`. In cross-validation, imputation statistics are recalculated exclusively on training folds.

### 6.2 Out-of-Distribution & Boundary Detection Logic
- **Boundary Guardrail:** Flags any risk score in the critical transition range $0.40 \le p \le 0.60$.
- **Plausibility Guardrail:** Flags any non-zero feature value outside the physiologically observed bounds in `PLAUSIBLE`.
- **Clinical Action:** Prompts the user to schedule clinical diagnostic laboratory work (fasting plasma glucose or HbA1c test).

### 6.3 Missing Data Imputation Protocols
- In clinical practice, physiological measurements such as Insulin or Skin Thickness are frequently omitted during routine triage.
- In the Pima dataset, missing values were recorded as `0`.
- The system automatically transforms zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` into `np.nan` and replaces them with training medians, avoiding bias caused by treating `0` as an actual physiological measurement.

---

## 7. Verification, Validation & Traceability Matrix (VTM)

### 7.1 Test Traceability Matrix
The following matrix demonstrates that every software requirement and algorithmic guarantee is verified by automated integration tests in `tests/test_pipeline.py`:

| Requirement ID | Architectural Requirement | Verification Test Method | Test Status |
|---|---|---|---|
| **REQ-01** | Data integrity & binary target distribution | `test_dataset_shape` | **Passed** |
| **REQ-02** | Leakage-free stratified train/test split | `test_split_is_stratified_and_disjoint` | **Passed** |
| **REQ-03** | Imputer strictly uses training set statistics | `test_no_leakage_imputer_uses_train_only` | **Passed** |
| **REQ-04** | Zeros in biomarker columns treated as missing | `test_zero_treated_as_missing` | **Passed** |
| **REQ-05** | Sigmoid calibration preserves or improves Brier score | `test_calibration_does_not_hurt_brier` | **Passed** |
| **REQ-06** | Epistemic uncertainty flags boundary & extreme values | `test_uncertainty_flags_borderline_and_out_of_range` | **Passed** |
| **REQ-07** | Fairlearn evaluates Age and BMI cohorts correctly | `test_fairness_groups_and_report` | **Passed** |
| **REQ-08** | Clinical advice engine flags hypertension & pre-diabetes | `test_advice` | **Passed** |

---

## 8. Conclusion & Assignment Checklist

| Deliverable Item | Status | Verification Reference |
|---|---|---|
| **Process Flowchart 1 (Training & Calibration)** | Complete | Section 2.1 (Mermaid Flowchart) |
| **Process Flowchart 2 (Inference & Uncertainty)** | Complete | Section 2.2 (Mermaid Flowchart) |
| **Process Flowchart 3 (Fairness Evaluation)** | Complete | Section 2.3 (Mermaid Flowchart) |
| **UML Class Diagram** | Complete | Section 3.1 (Mermaid Class Diagram) |
| **UML Sequence Diagram (Inference)** | Complete | Section 3.2 (Mermaid Sequence Diagram) |
| **UML Sequence Diagram (Training)** | Complete | Section 3.3 (Mermaid Sequence Diagram) |
| **UML State Machine Diagram** | Complete | Section 3.4 (Mermaid State Diagram) |
| **UML Component Diagram** | Complete | Section 3.5 (Mermaid Component Diagram) |
| **UML Use Case Diagram** | Complete | Section 3.6 (Mermaid Use Case Diagram) |
| **DFD Level 0 (Context Diagram)** | Complete | Section 4.1 (Mermaid DFD) |
| **DFD Level 1 (System Decomposition)** | Complete | Section 4.2 (Mermaid DFD) |
| **DFD Level 2 (Detailed Inference Sub-Process)** | Complete | Section 4.3 (Mermaid DFD) |
| **Data Dictionary & Mathematical Formulations** | Complete | Section 5 (Tables & LaTeX Formulas) |
| **Safety & Clinical Disclaimers** | Complete | Section 1.2 & Section 6 |
| **Verification Traceability Matrix** | Complete | Section 7 (8 Unit & Integration Tests) |
