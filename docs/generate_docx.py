"""Generate an academic-grade, professionally formatted Word document (.docx)
for the GlucoSense-AI Detailed Design Document assignment.
"""
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_callout(doc, text, title="NOTE / IMPORTANT NOTICE", bg_hex="F0F4F8", border_hex="0052CC"):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    
    cell = table.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_background(cell, bg_hex)
    set_cell_margins(cell, top=140, bottom=140, left=200, right=200)
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    run_title = p.add_run(f"[{title}]\n")
    run_title.bold = True
    run_title.font.size = Pt(10)
    run_title.font.color.rgb = RGBColor(0x00, 0x52, 0xCC)
    
    run_body = p.add_run(text)
    run_body.font.size = Pt(9.5)
    run_body.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    doc.add_paragraph()

def build_docx():
    doc = docx.Document()
    
    # Configure 1-inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
    # Styles
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)
    
    # Title Page
    p_pre = doc.add_paragraph()
    p_pre.paragraph_format.space_before = Pt(36)
    p_pre.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_pre.add_run("ACADEMIC SOFTWARE ENGINEERING ASSIGNMENT SPECIFICATION")
    r_sub.font.size = Pt(10)
    r_sub.font.bold = True
    r_sub.font.color.rgb = RGBColor(0x00, 0x52, 0xCC)
    
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run("Detailed Design Document (DDD)\nModule Specification")
    r_title.font.size = Pt(24)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(24)
    r_sub2 = p_sub.add_run("System Architecture, Process Flowcharts, UML Modeling & Data Flow Diagrams\nfor GlucoSense-AI Clinical Decision-Support System")
    r_sub2.font.size = Pt(13)
    r_sub2.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
    
    # Metadata Table
    meta_table = doc.add_table(rows=6, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Project Name", "GlucoSense-AI — Trustworthy Diabetes Risk Decision-Support"),
        ("Document Identifier", "DDD-GLUCO-AI-2026-V2"),
        ("Subject / Course", "Software Architecture & Applied Machine Learning Systems"),
        ("Target Platform", "Python 3.13 / Scikit-Learn / Streamlit / Fairlearn / SHAP"),
        ("Classification", "Academic Engineering Design Assignment & Audit Spec"),
        ("Status & Version", "Approved for Implementation — Version 2.0 (November 2026)")
    ]
    for i, (k, v) in enumerate(meta_data):
        row = meta_table.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width, c1.width = Inches(2.2), Inches(4.3)
        c0.text, c1.text = k, v
        c0.paragraphs[0].runs[0].bold = True
        set_cell_background(c0, "F3F4F6")
        set_cell_margins(c0, 60, 60, 100, 100)
        set_cell_margins(c1, 60, 60, 100, 100)
        
    doc.add_page_break()
    
    # Executive Summary
    h1 = doc.add_heading("1. Executive Summary & Architectural Overview", level=1)
    h1.paragraph_format.space_before = Pt(12)
    h1.paragraph_format.space_after = Pt(6)
    
    doc.add_paragraph(
        "GlucoSense-AI is a machine learning-powered clinical decision-support system designed to assess "
        "the risk of type 2 diabetes mellitus using the benchmark Pima Indians Diabetes dataset. "
        "The system is engineered around the core tenets of Trustworthy Artificial Intelligence: "
        "leakage-free data transformations, rigorous 5-fold cross-validation benchmarking, "
        "post-hoc Platt probability calibration, multi-criteria uncertainty guardrails, "
        "local and global SHAP explainability, and algorithmic fairness auditing across age and BMI cohorts."
    )
    
    add_callout(
        doc,
        "Regulatory Boundary Notice: GlucoSense-AI is an educational decision-support aid and not a "
        "certified medical device (Non-SaMD). It does not provide clinical diagnoses. "
        "All predictions and diet suggestions must be interpreted by a certified healthcare professional.",
        title="IMPORTANT REGULATORY & CLINICAL SAFETY NOTICE",
        bg_hex="FFFBEB",
        border_hex="B45309"
    )
    
    doc.add_heading("1.1 Subsystem Module Deconstruction (M1 - M8)", level=2)
    
    # Module Table
    modules = [
        ("M1", "Preprocessing & Pipeline", "src/preprocess.py", "Sanitizes zeros, implements median imputation and z-score scaling inside Pipeline to prevent data leakage."),
        ("M2", "Model Training & CV", "src/train.py", "Performs stratified 5-fold CV across 6 classifier families and selects the top model by ROC-AUC."),
        ("M3", "Calibration & Metrics", "src/calibrate.py, src/evaluate.py", "Fits Platt sigmoid calibrator on out-of-fold predictions, computes Brier scores and reliability curves."),
        ("M4", "Uncertainty Guardrail", "src/uncertainty.py", "Detects boundary risks (40%-60%) and out-of-distribution biomarker inputs."),
        ("M5", "SHAP Explainability", "src/explain.py", "Generates local waterfall plots and global beeswarm importance charts."),
        ("M6", "Fairness & Parity", "src/fairness.py", "Audits Demographic Parity and Equalized Opportunity across Age and BMI strata using Fairlearn."),
        ("M7", "Clinical Advisory", "src/advice.py", "Applies clinical rules for glucose, BP, and BMI to generate tailored lifestyle suggestions."),
        ("M8", "Decision-Support UI", "app/streamlit_app.py", "Interactive multi-tab dashboard orchestrating model scoring, explanations, and fairness.")
    ]
    
    t_mod = doc.add_table(rows=len(modules)+1, cols=4)
    t_mod.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Module ID", "Module Name", "Source File", "Primary Engineering Responsibility"]
    hdr_row = t_mod.rows[0]
    for idx, h in enumerate(headers):
        cell = hdr_row.cells[idx]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "1E3A8A")
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_margins(cell, 80, 80, 100, 100)
        
    for r_idx, m in enumerate(modules):
        row = t_mod.rows[r_idx+1]
        for c_idx, val in enumerate(m):
            cell = row.cells[c_idx]
            cell.text = val
            set_cell_margins(cell, 60, 60, 80, 80)
            if r_idx % 2 == 1:
                set_cell_background(cell, "F9FAFB")
    
    doc.add_page_break()
    
    # Section 2: Flowcharts
    doc.add_heading("2. Process Flowcharts (System Workflows)", level=1)
    
    doc.add_heading("2.1 Flowchart 1: End-to-End Offline Training & Calibration Pipeline", level=2)
    doc.add_paragraph(
        "The offline training workflow processes raw clinical data through a leakage-free Scikit-Learn pipeline, "
        "benchmarks 6 classifier architectures, fits Platt sigmoid calibration, and serializes production artifacts."
    )
    
    fc1_text = (
        "[Start: src/train.py]\n"
        "  │\n"
        "  ▼\n"
        "[Load Raw Data: data/diabetes.csv (768 rows, 9 cols)]\n"
        "  │\n"
        "  ▼\n"
        "[Stratified Train/Test Split: 80% Train (614 rows) / 20% Held-Out Test (154 rows)]\n"
        "  │\n"
        "  ├──► [Quarantine Held-Out Test Set (models/test.csv)] (Untouched during training)\n"
        "  │\n"
        "  ▼\n"
        "[Instantiate 6 Classifiers: Logistic Reg, Decision Tree, Random Forest, SVM-RBF, KNN, Naive Bayes]\n"
        "  │\n"
        "  ▼\n"
        "[Execute 5-Fold Stratified Cross-Validation on Training Set]\n"
        "  │   ├── Step 1: zero_to_nan (Glucose, BP, Skin, Insulin, BMI)\n"
        "  │   ├── Step 2: SimpleImputer (strategy='median') fitted on train folds\n"
        "  │   ├── Step 3: StandardScaler() fitted on train folds\n"
        "  │   └── Step 4: Estimator scoring (Accuracy, Precision, Recall, F1, ROC-AUC)\n"
        "  │\n"
        "  ▼\n"
        "[Identify Best Model by ROC-AUC: Logistic Regression (Mean AUC ~0.843)]\n"
        "  │\n"
        "  ▼\n"
        "[Fit CalibratedClassifierCV(method='sigmoid', cv=5) on Training Set]\n"
        "  │\n"
        "  ▼\n"
        "[Unquarantine Held-Out Test Set & Evaluate Uncalibrated vs. Calibrated Models]\n"
        "  │\n"
        "  ▼\n"
        "[Generate reports/reliability.png & reports/metrics.json]\n"
        "  │\n"
        "  ▼\n"
        "[Serialize Production Model: models/model.joblib, train.csv, test.csv]\n"
        "  │\n"
        "  ▼\n"
        "[End: Training Pipeline Complete]"
    )
    p_fc1 = doc.add_paragraph()
    r_fc1 = p_fc1.add_run(fc1_text)
    r_fc1.font.name = 'Courier New'
    r_fc1.font.size = Pt(8.5)
    
    doc.add_heading("2.2 Flowchart 2: Real-Time Patient Risk Inference & Guardrail Flow", level=2)
    doc.add_paragraph(
        "The real-time inference workflow accepts patient biomarkers via Streamlit, applies pipelined transformations, "
        "computes calibrated probability, validates decision boundaries and plausibility ranges, queries SHAP, "
        "and produces tailored dietary/lifestyle advice."
    )
    
    fc2_text = (
        "[User Inputs Patient Biomarkers in Streamlit Sidebar]\n"
        "  │\n"
        "  ▼\n"
        "[Assemble 1-row Pandas DataFrame: X[FEATURES]]\n"
        "  │\n"
        "  ▼\n"
        "[Execute model.predict_proba(X) via Calibrated Pipeline]\n"
        "  │   ├── zero_to_nan -> SimpleImputer(median) -> StandardScaler -> Logistic Regression -> Sigmoid\n"
        "  │   └── Extract Calibrated Probability: p = proba[0, 1]\n"
        "  │\n"
        "  ▼\n"
        "[Uncertainty Evaluation: assess_uncertainty(p, row, low=0.40, high=0.60)]\n"
        "  │\n"
        "  ├── Decision Boundary Check: Is 0.40 <= p <= 0.60?\n"
        "  │     └── YES ──► Flag Borderline Risk Alert\n"
        "  │\n"
        "  ├── Plausibility Range Audit: Are non-zero values within PLAUSIBLE bounds?\n"
        "  │     └── NO  ──► Flag Out-of-Distribution Input Alert\n"
        "  │\n"
        "  └── Confidence Calculation: confidence = |p - 0.5| * 2\n"
        "  │\n"
        "  ▼\n"
        "[Explainability Dispatch: explain(explainer, X)]\n"
        "  │   └── Generate Matplotlib SHAP Waterfall Plot (Red = Increases Risk, Blue = Decreases Risk)\n"
        "  │\n"
        "  ▼\n"
        "[Clinical Advisory Dispatch: assess(row) & suggestions(row, p)]\n"
        "  │   └── Generate Vitals Badges & Risk-Stratified Nutrition/Exercise Guidelines\n"
        "  │\n"
        "  ▼\n"
        "[Render Multi-Tab Streamlit Dashboard UI]"
    )
    p_fc2 = doc.add_paragraph()
    r_fc2 = p_fc2.add_run(fc2_text)
    r_fc2.font.name = 'Courier New'
    r_fc2.font.size = Pt(8.5)
    
    doc.add_page_break()
    
    # Section 3: UML Diagrams
    doc.add_heading("3. Unified Modeling Language (UML) Diagrams", level=1)
    
    doc.add_heading("3.1 UML Diagram 1: Comprehensive Class Diagram", level=2)
    doc.add_paragraph(
        "The class diagram details the structural relationships, classes, Scikit-Learn wrapper hierarchy, "
        "utility dataclasses, and method signatures."
    )
    
    uml_cls = (
        "+-----------------------------------------------------------------------------------+\n"
        "| PreprocessConfig (src.preprocess)                                                 |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "| + FEATURES: list[str] = ['Pregnancies', 'Glucose', 'BloodPressure', ...]         |\n"
        "| + ZERO_IS_MISSING: list[str] = ['Glucose', 'BloodPressure', 'SkinThickness', ...] |\n"
        "| + load_data(path: Path) -> DataFrame                                              |\n"
        "| + split_data(df: DataFrame, test_size: float = 0.2) -> tuple                      |\n"
        "| + zero_to_nan(X: DataFrame) -> DataFrame                                          |\n"
        "| + build_pipeline(model: BaseEstimator) -> Pipeline                                |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "                                         │\n"
        "                                         ▼ constructs\n"
        "+-----------------------------------------------------------------------------------+\n"
        "| sklearn.pipeline.Pipeline                                                         |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "| + steps: [('zero_to_nan', ...), ('impute', ...), ('scale', ...), ('model', ...)]  |\n"
        "| + fit(X, y) -> Pipeline                                                           |\n"
        "| + predict_proba(X) -> ndarray                                                     |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "                                         ▲\n"
        "                                         │ wrapped by\n"
        "+-----------------------------------------------------------------------------------+\n"
        "| sklearn.calibration.CalibratedClassifierCV                                        |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "| + estimator: Pipeline                                                             |\n"
        "| + method: str = 'sigmoid'                                                         |\n"
        "| + cv: int = 5                                                                     |\n"
        "| + fit(X, y) -> CalibratedClassifierCV                                             |\n"
        "| + predict_proba(X) -> ndarray                                                     |\n"
        "+-----------------------------------------------------------------------------------+\n"
        "          ▲                               ▲                             ▲\n"
        "          │ queries                       │ queries                     │ queries\n"
        "+-----------------------+  +----------------------------+  +------------------------+\n"
        "| StreamlitApp          |  | UncertaintyEngine          |  | ExplainEngine          |\n"
        "| (app.streamlit_app)   |  | (src.uncertainty)          |  | (src.explain)          |\n"
        "+-----------------------+  +----------------------------+  +------------------------+\n"
        "| + load() -> tuple     |  | + PLAUSIBLE: dict          |  | + make_explainer(...)  |\n"
        "| + main() -> void      |  | + assess_uncertainty(...)  |  | + explain(...)         |\n"
        "+-----------------------+  +----------------------------+  | + waterfall_figure()   |\n"
        "                                         │ instantiates    +------------------------+\n"
        "                                         ▼\n"
        "                           +----------------------------+\n"
        "                           | Uncertainty (dataclass)    |\n"
        "                           +----------------------------+\n"
        "                           | + uncertain: bool          |\n"
        "                           | + reasons: list[str]       |\n"
        "                           | + confidence: float        |\n"
        "                           +----------------------------+"
    )
    p_cls = doc.add_paragraph()
    r_cls = p_cls.add_run(uml_cls)
    r_cls.font.name = 'Courier New'
    r_cls.font.size = Pt(8.0)
    
    doc.add_heading("3.2 UML Diagram 2: Sequence Diagram — Interactive Patient Inference", level=2)
    doc.add_paragraph(
        "Chronological trace of runtime interaction between Clinician, Streamlit UI, Cache, Pipeline, "
        "Uncertainty Engine, SHAP Explainer, and Clinical Advisory Module."
    )
    
    uml_seq = (
        "Clinician        StreamlitApp         CalibratedPipeline     UncertaintyEngine     SHAPExplainer     AdviceEngine\n"
        "   │                  │                       │                     │                   │                 │\n"
        "   ├── 1. Enter Vitals│                       │                     │                   │                 │\n"
        "   │─────────────────►│                       │                     │                   │                 │\n"
        "   │                  ├── 2. predict_proba(X) │                     │                   │                 │\n"
        "   │                  │──────────────────────►│                     │                   │                 │\n"
        "   │                  │   (impute->scale->LR->Platt)                │                   │                 │\n"
        "   │                  │◄──────────────────────│                     │                   │                 │\n"
        "   │                  │   3. Return proba p   │                     │                   │                 │\n"
        "   │                  │                                             │                   │                 │\n"
        "   │                  ├── 4. assess_uncertainty(p, row) ────────────►│                   │                 │\n"
        "   │                  │◄────────────────────────────────────────────│                   │                 │\n"
        "   │                  │   5. Return Uncertainty(flag, reasons, conf)│                   │                 │\n"
        "   │                  │                                                                 │                 │\n"
        "   │                  ├── 6. explain(explainer, X) ────────────────────────────────────►│                 │\n"
        "   │                  │◄────────────────────────────────────────────────────────────────│                 │\n"
        "   │                  │   7. Return Explanation Object & Waterfall Figure               │                 │\n"
        "   │                  │                                                                                   │\n"
        "   │                  ├── 8. assess(row) & suggestions(row, p) ──────────────────────────────────────────►│\n"
        "   │                  │◄──────────────────────────────────────────────────────────────────────────────────│\n"
        "   │                  │   9. Return Vitals Badges & Tailored Lifestyle Plan                               │\n"
        "   │                  │\n"
        "   │◄─────────────────┤ 10. Render Complete Dashboard (Risk Metric, Badges, Waterfall Plot, Diet Tabs)\n"
        "   │  Displays UI     │\n"
        "   ▼                  ▼"
    )
    p_seq = doc.add_paragraph()
    r_seq = p_seq.add_run(uml_seq)
    r_seq.font.name = 'Courier New'
    r_seq.font.size = Pt(8.0)
    
    doc.add_heading("3.3 UML Diagram 3: State Machine Diagram — Patient Assessment Lifecycle", level=2)
    doc.add_paragraph(
        "Models the finite state transitions an evaluation session undergoes: from Standby to Ingestion, "
        "Boundary Audit, Platt Sigmoid Calibration, Uncertainty State, and Rendering."
    )
    
    uml_state = (
        "  [State: STANDBY / IDLE]\n"
        "            │\n"
        "            ▼ (User enters feature parameters)\n"
        "  [State: INGESTION & RANGE AUDIT]\n"
        "            │\n"
        "            ├── Values outside PLAUSIBLE ──► Flag Anomaly (Reason appended)\n"
        "            └── All values valid ──────────► In-Distribution Path\n"
        "            │\n"
        "            ▼\n"
        "  [State: PIPELINED INFERENCE]\n"
        "            ├── 1. Replace 0 with NaN in sensitive columns\n"
        "            ├── 2. Median imputation (training fold medians)\n"
        "            ├── 3. Standard scaling z = (x - mu) / sigma\n"
        "            ├── 4. Logit computation z = w^T x + b\n"
        "            └── 5. Sigmoid calibration p = 1 / (1 + exp(A*z + B))\n"
        "            │\n"
        "            ▼\n"
        "  [State: UNCERTAINTY TRIAGE]\n"
        "            ├── If 0.40 <= p <= 0.60 ──► [Substate: BORDERLINE ALERT]\n"
        "            └── If p < 0.40 or p > 0.60 ─► [Substate: DECISIVE CONFIDENCE]\n"
        "            │\n"
        "            ▼\n"
        "  [State: EXPLAINABILITY & ADVISORY SYNTHESIS]\n"
        "            ├── Compute local additive Shapley values\n"
        "            ├── Generate Matplotlib waterfall visualization\n"
        "            └── Evaluate vitals and build diet/lifestyle plan\n"
        "            │\n"
        "            ▼\n"
        "  [State: DASHBOARD RENDERED] ──► Transitions back to STANDBY on input change"
    )
    p_state = doc.add_paragraph()
    r_state = p_state.add_run(uml_state)
    r_state.font.name = 'Courier New'
    r_state.font.size = Pt(8.0)
    
    doc.add_page_break()
    
    # Section 4: Data Flow Diagrams
    doc.add_heading("4. Data Flow Diagrams (DFD)", level=1)
    
    doc.add_heading("4.1 DFD Level 0: Context Diagram", level=2)
    doc.add_paragraph(
        "Defines the system boundary, external entities (Clinician, ML Auditor, Clinical Dataset Repository), "
        "and primary incoming/outgoing information flows."
    )
    
    dfd0_text = (
        "  +─────────────────────────+\n"
        "  | Clinician / End-User    |\n"
        "  +─────────────────────────+\n"
        "        │             ▲\n"
        "        │ (Inputs:    │ (Outputs: Calibrated Risk, Confidence,\n"
        "        │  Biomarkers)│  SHAP Waterfall, Diet/Lifestyle Guidance)\n"
        "        ▼             │\n"
        "  +─────────────────────────────────────────────────────────+\n"
        "  |  [0.0] GlucoSense-AI Clinical Decision Support System    |\n"
        "  +─────────────────────────────────────────────────────────+\n"
        "        ▲             ▲             ▲\n"
        "        │             │             │ (Persists / Reads)\n"
        "        │ (Raw Data)  │ (Audit)     ▼\n"
        "  +────────────────+  │       +─────────────────────────────+\n"
        "  | Dataset Repo   |  │       | FileSystem Storage          |\n"
        "  | (diabetes.csv) |  │       | (model.joblib, reports/)    |\n"
        "  +────────────────+  │       +─────────────────────────────+\n"
        "                      │\n"
        "  +─────────────────────────+\n"
        "  | ML Auditor / Researcher |\n"
        "  | (Fairness & CV Audits)  |\n"
        "  +─────────────────────────+"
    )
    p_dfd0 = doc.add_paragraph()
    r_dfd0 = p_dfd0.add_run(dfd0_text)
    r_dfd0.font.name = 'Courier New'
    r_dfd0.font.size = Pt(8.5)
    
    doc.add_heading("4.2 DFD Level 1: Subsystem Decomposition Diagram", level=2)
    doc.add_paragraph(
        "Decomposes the system into 8 functional processes (P1-P8) and 4 persistent data stores (D1-D4)."
    )
    
    dfd1_text = (
        "[D1: Raw Dataset] ──► [1.0 Ingestion & Stratified Split]\n"
        "                             ├── Train Split (80%) ──► [D2: Splits Store (train.csv)]\n"
        "                             └── Test Split (20%)  ──► [D2: Splits Store (test.csv)]\n"
        "                                                             │\n"
        "[D2: train.csv] ──► [2.0 Stratified 5-Fold CV Benchmarking]  │\n"
        "                             │                               │\n"
        "                             ▼ Best Candidate Model          │\n"
        "                    [3.0 Post-hoc Platt Sigmoid Calibration] │\n"
        "                             ├── Persists ───────────────────► [D3: Serialized model.joblib]\n"
        "                             └── Computes Brier & Curves ───► [D4: Reports & Metrics Store]\n"
        "\n"
        "[Clinician Inputs] ──► [4.0 Real-Time Pipelined Scoring] ◄── [D3: model.joblib]\n"
        "                             │\n"
        "                             ├── Calibrated Probability p ──► [5.0 Uncertainty & Boundary Triage]\n"
        "                             │                                       │\n"
        "                             │                                       ▼\n"
        "                             │                             [Uncertainty Flags & Confidence]\n"
        "                             │\n"
        "                             └── Transformed Features ──────► [6.0 SHAP Attribution Engine] ◄── [D2: train background]\n"
        "                                                                     │\n"
        "                                                                     ▼\n"
        "                                                           [SHAP Waterfall Visualization]\n"
        "\n"
        "[Clinician Inputs] ──► [8.0 Clinical Assessment & Advisory Engine] ◄── [Probability p]\n"
        "                             │\n"
        "                             ▼\n"
        "                    [Tailored Nutrition & Exercise Plan]"
    )
    p_dfd1 = doc.add_paragraph()
    r_dfd1 = p_dfd1.add_run(dfd1_text)
    r_dfd1.font.name = 'Courier New'
    r_dfd1.font.size = Pt(8.5)
    
    doc.add_heading("4.3 DFD Level 2: Detailed Process Explosion Diagram (Scoring & Guardrails)", level=2)
    doc.add_paragraph(
        "Explodes Process 4.0 (Pipelined Scoring Engine) and Process 5.0 (Uncertainty Guardrails) into sub-steps."
    )
    
    dfd2_text = (
        "[Raw Feature Vector] ──► [4.1 Zero-to-NaN Replacement] (Glucose, BP, Skin, Insulin, BMI)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [4.2 SimpleImputer] (Median strategy, fitted on train folds only)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [4.3 StandardScaler] (z = (x - mu) / sigma)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [4.4 Logistic Regression Logit Calculation] (z = w^T x + b)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [4.5 Platt Sigmoid Calibration] (p = 1 / (1 + exp(A*z + B)))\n"
        "                                 │\n"
        "                                 ├──► [Calibrated Risk Probability p]\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [5.1 Decision Boundary Proximity Check] (Is 0.40 <= p <= 0.60?)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [5.2 Plausibility Range Audit] (Checks PLAUSIBLE dictionary)\n"
        "                                 │\n"
        "                                 ▼\n"
        "                         [5.3 Confidence Score Calculation] (confidence = |p - 0.5| * 2)"
    )
    p_dfd2 = doc.add_paragraph()
    r_dfd2 = p_dfd2.add_run(dfd2_text)
    r_dfd2.font.name = 'Courier New'
    r_dfd2.font.size = Pt(8.5)
    
    doc.add_page_break()
    
    # Section 5: Data Dictionary & Math
    doc.add_heading("5. Data Dictionary & Interface Specifications", level=1)
    
    doc.add_heading("5.1 Patient Input Features & Plausibility Boundaries", level=2)
    
    feature_table_data = [
        ("Pregnancies", "Number of pregnancies", "Integer", "Count", "2 (0-20)", "[0, 20]", "Valid physical zero"),
        ("Glucose", "Plasma glucose (2h OGTT)", "Integer", "mg/dL", "120 (0-300)", "[40, 300]", "Missing -> Imputed"),
        ("BloodPressure", "Diastolic blood pressure", "Integer", "mmHg", "70 (0-140)", "[30, 140]", "Missing -> Imputed"),
        ("SkinThickness", "Triceps fold thickness", "Integer", "mm", "20 (0-100)", "[5, 100]", "Missing -> Imputed"),
        ("Insulin", "2-Hour serum insulin", "Integer", "uU/mL", "0 (0-900)", "[10, 900]", "Missing -> Imputed"),
        ("BMI", "Body Mass Index", "Float", "kg/m^2", "28.0 (0-70)", "[12, 70]", "Missing -> Imputed"),
        ("DiabetesPedigree", "Genetic pedigree score", "Float", "Score", "0.40 (0-2.5)", "[0.05, 2.5]", "Valid non-zero"),
        ("Age", "Patient age in years", "Integer", "Years", "35 (18-100)", "[18, 100]", "Valid integer")
    ]
    
    t_feat = doc.add_table(rows=len(feature_table_data)+1, cols=7)
    t_feat.alignment = WD_TABLE_ALIGNMENT.CENTER
    f_headers = ["Feature", "Description", "Type", "Units", "UI Default", "Plausible", "Zero Semantics"]
    for idx, h in enumerate(f_headers):
        cell = t_feat.rows[0].cells[idx]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "1E3A8A")
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_margins(cell, 60, 60, 60, 60)
        
    for r_idx, row_data in enumerate(feature_table_data):
        row = t_feat.rows[r_idx+1]
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = val
            set_cell_margins(cell, 50, 50, 50, 50)
            if r_idx % 2 == 1:
                set_cell_background(cell, "F9FAFB")
                
    doc.add_heading("5.2 Mathematical Formulations", level=2)
    doc.add_paragraph("1. Platt Sigmoid Probability Calibration:\n   P(Y=1 | x) = 1 / (1 + exp(A * f(x) + B))")
    doc.add_paragraph("2. Brier Score Loss (Calibration Goodness-of-Fit):\n   Brier = (1 / N) * SUM( (p_i - y_i)^2 )")
    doc.add_paragraph("3. Epistemic Confidence Score:\n   Confidence = 2 * |p - 0.5|  in [0, 1]")
    doc.add_paragraph("4. Additive Feature Attribution (SHAP):\n   f(x) = phi_0 + SUM( phi_j(x) )")
    doc.add_paragraph("5. Algorithmic Disparity Metric:\n   Gap = max(subgroup_metric) - min(subgroup_metric)")
    
    doc.add_page_break()
    
    # Section 6: Verification Matrix
    doc.add_heading("6. Verification Traceability Matrix (VTM)", level=1)
    
    vtm_data = [
        ("REQ-01", "Data integrity & binary distribution (768 rows, 9 cols)", "test_dataset_shape", "PASSED"),
        ("REQ-02", "Leakage-free stratified train/test split (80/20)", "test_split_is_stratified_and_disjoint", "PASSED"),
        ("REQ-03", "Median imputer strictly uses training statistics", "test_no_leakage_imputer_uses_train_only", "PASSED"),
        ("REQ-04", "Zeros in biomarker columns treated as missing", "test_zero_treated_as_missing", "PASSED"),
        ("REQ-05", "Sigmoid calibration preserves or improves Brier score", "test_calibration_does_not_hurt_brier", "PASSED"),
        ("REQ-06", "Epistemic uncertainty flags boundary & extreme values", "test_uncertainty_flags_borderline_and_out_of_range", "PASSED"),
        ("REQ-07", "Fairlearn evaluates Age & BMI cohorts accurately", "test_fairness_groups_and_report", "PASSED"),
        ("REQ-08", "Clinical advice engine flags hypertension & prediabetes", "test_advice", "PASSED")
    ]
    
    t_vtm = doc.add_table(rows=len(vtm_data)+1, cols=4)
    t_vtm.alignment = WD_TABLE_ALIGNMENT.CENTER
    vtm_headers = ["Requirement ID", "Architectural Requirement", "Automated Pytest Function", "Verification Result"]
    for idx, h in enumerate(vtm_headers):
        cell = t_vtm.rows[0].cells[idx]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "1E3A8A")
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_margins(cell, 80, 80, 80, 80)
        
    for r_idx, row_data in enumerate(vtm_data):
        row = t_vtm.rows[r_idx+1]
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = val
            set_cell_margins(cell, 60, 60, 60, 60)
            if c_idx == 3:
                cell.paragraphs[0].runs[0].bold = True
                cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x05, 0x96, 0x69)
            if r_idx % 2 == 1:
                set_cell_background(cell, "F9FAFB")
                
    doc.add_heading("7. Assignment Submission Checklist & Sign-Off", level=1)
    
    checklist = [
        ("Process Flowchart 1 (Offline Training & Calibration)", "Complete (Section 2.1)"),
        ("Process Flowchart 2 (Real-Time Inference & Guardrails)", "Complete (Section 2.2)"),
        ("UML Diagram 1 (Comprehensive Class Diagram)", "Complete (Section 3.1)"),
        ("UML Diagram 2 (Sequence Diagram - Inference)", "Complete (Section 3.2)"),
        ("UML Diagram 3 (State Machine Diagram)", "Complete (Section 3.3)"),
        ("DFD Level 0 (System Context Diagram)", "Complete (Section 4.1)"),
        ("DFD Level 1 (Subsystem Decomposition Diagram)", "Complete (Section 4.2)"),
        ("DFD Level 2 (Detailed Process Explosion Diagram)", "Complete (Section 4.3)"),
        ("Data Dictionary & Physiological Plausibility Table", "Complete (Section 5.1)"),
        ("Mathematical Formulations (Platt, Brier, SHAP, Fairlearn)", "Complete (Section 5.2)"),
        ("Verification Traceability Matrix (Pytest Suite)", "Complete (Section 6.0)")
    ]
    
    t_chk = doc.add_table(rows=len(checklist)+1, cols=2)
    t_chk.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, h in enumerate(["Assignment Deliverable Component", "Specification Status"]):
        cell = t_chk.rows[0].cells[idx]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "1E3A8A")
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_margins(cell, 60, 60, 80, 80)
        
    for r_idx, (k, v) in enumerate(checklist):
        row = t_chk.rows[r_idx+1]
        c0, c1 = row.cells[0], row.cells[1]
        c0.text, c1.text = k, v
        set_cell_margins(c0, 50, 50, 60, 60)
        set_cell_margins(c1, 50, 50, 60, 60)
        c1.paragraphs[0].runs[0].bold = True
        if r_idx % 2 == 1:
            set_cell_background(c0, "F9FAFB")
            set_cell_background(c1, "F9FAFB")
            
    out_path = Path("docs/GlucoSense_AI_Detailed_Design_Document.docx")
    doc.save(str(out_path))
    print(f"Successfully generated Word document at: {out_path.resolve()} ({out_path.stat().st_size} bytes)")

if __name__ == "__main__":
    build_docx()
