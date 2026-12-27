"""Unit Test Verification for 30% Checkpoint Core Modules."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.preprocess import load_data, split_data, build_pipeline, FEATURES, ZERO_IS_MISSING

def run_tests():
    print("=" * 65)
    print(" CORE MODULE UNIT TESTING REPORT (30% CHECKPOINT)")
    print("=" * 65)
    
    passed = 0
    total = 0

    # Test 1: Dataset Shape & Target Integrity
    total += 1
    print("\n[TEST 1] Verifying Dataset Dimensions and Target Distribution...")
    df = load_data()
    assert df.shape == (768, 9), f"Expected (768, 9), got {df.shape}"
    assert set(df['Outcome']) == {0, 1}, "Outcome must be binary {0, 1}"
    print(" -> PASSED: Shape (768, 9) and Target {0, 1} verified.")
    passed += 1

    # Test 2: Stratified Split Disjointness and Proportion
    total += 1
    print("\n[TEST 2] Verifying Stratified Split Integrity...")
    X_tr, X_te, y_tr, y_te = split_data(df)
    assert set(X_tr.index).isdisjoint(X_te.index), "Train and Test indices must be completely disjoint!"
    ratio_diff = abs(y_tr.mean() - y_te.mean())
    assert ratio_diff < 0.02, f"Stratification deviation too large: {ratio_diff}"
    print(f" -> PASSED: Disjoint sets confirmed. Class parity difference = {ratio_diff:.4f} (< 0.02).")
    passed += 1

    # Test 3: No Data Leakage in Median Imputer
    total += 1
    print("\n[TEST 3] Verifying Leakage-Free Preprocessing (Train-Fold-Only Statistics)...")
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    train_glucose_median = X_tr["Glucose"].replace(0, np.nan).median()
    glucose_idx = FEATURES.index("Glucose")
    pipe_imputer_val = pipe.named_steps["impute"].statistics_[glucose_idx]
    assert np.isclose(pipe_imputer_val, train_glucose_median), f"Imputer leaked or mismatched: {pipe_imputer_val} vs {train_glucose_median}"
    print(f" -> PASSED: Pipeline imputer median ({pipe_imputer_val}) equals X_train median ({train_glucose_median}).")
    passed += 1

    # Test 4: Equivalence of 0 and NaN in Physiological Features
    total += 1
    print("\n[TEST 4] Verifying 0 vs NaN Equivalence in Pipeline Ingestion...")
    sample_a = X_tr.iloc[[0]].copy()
    sample_b = X_tr.iloc[[0]].copy()
    sample_a["Insulin"] = 0
    sample_b["Insulin"] = np.nan
    prob_a = pipe.predict_proba(sample_a)[0, 1]
    prob_b = pipe.predict_proba(sample_b)[0, 1]
    assert np.isclose(prob_a, prob_b), f"Probabilities differ: {prob_a} vs {prob_b}"
    print(f" -> PASSED: Insulin=0 and Insulin=NaN yield identical predicted probability ({prob_a:.4f}).")
    passed += 1

    # Test 5: End-to-End Prediction Generation
    total += 1
    print("\n[TEST 5] Verifying Prediction Probability Bounds [0, 1]...")
    sample_features = pd.DataFrame([[2, 120, 70, 20, 0, 28, 0.4, 35]], columns=FEATURES)
    p = pipe.predict_proba(sample_features)[0, 1]
    assert 0.0 <= p <= 1.0, f"Probability out of bounds: {p}"
    print(f" -> PASSED: Valid probability generated: {p:.4f} ({p:.2%}).")
    passed += 1

    print("\n" + "=" * 65)
    print(f" TEST SUMMARY: {passed}/{total} TESTS PASSED (100% SUCCESS RATE)")
    print("=" * 65)

if __name__ == "__main__":
    run_tests()

