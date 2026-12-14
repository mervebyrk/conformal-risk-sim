"""Unit tests for Conformal Prediction, 3-zone HITL routing, drift replay, and SHAP cards."""

import numpy as np
import pandas as pd

from risk_sim.data.loader import FEATURE_COLUMNS, TARGET_COLUMN
from risk_sim.decision.cost_matrix import ACTION_HITL_REVIEW, CostParameters
from risk_sim.decision.router import compare_strategies, route_conformal_decisions
from risk_sim.evaluation.drift_sim import simulate_drift_comparison
from risk_sim.models.conformal import (
    AdaptiveConformalClassifier,
    SplitConformalClassifier,
)
from risk_sim.models.explain import build_rationale_card


def test_split_conformal_empirical_coverage_guarantee() -> None:
    rng = np.random.default_rng(42)
    n_calib, n_test = 2_000, 2_000

    p_calib = rng.beta(1.5, 10.0, size=n_calib)
    y_calib = rng.binomial(1, p_calib)
    p_test = rng.beta(1.5, 10.0, size=n_test)
    y_test = rng.binomial(1, p_test)

    alpha = 0.10
    cp = SplitConformalClassifier(class_conditional=True).fit(y_calib, p_calib)
    res = cp.predict_sets(p_test, alpha=alpha)

    # Under exchangeability, empirical coverage should be close to or above 1 - alpha
    assert res.coverage(y_test) >= 1.0 - alpha - 0.03
    class_cov = res.class_coverage(y_test)
    assert class_cov[0] >= 1.0 - alpha - 0.04
    assert class_cov[1] >= 1.0 - alpha - 0.06


def test_router_respects_daily_capacity_and_prioritizes_expected_loss() -> None:
    params = CostParameters(fraud_loss_try=4_000.0, false_positive_cost_try=400.0)
    p_fraud = np.array([0.15, 0.45, 0.30, 0.60, 0.20, 0.50])
    pred_sets = np.array(["{0,1}", "{0,1}", "{0,1}", "{0,1}", "{0,1}", "{0,1}"])
    days = np.array([1, 1, 1, 1, 2, 2])

    routing = route_conformal_decisions(
        p_fraud=p_fraud,
        prediction_sets=pred_sets,
        day_indices=days,
        params=params,
        daily_capacity=2,
    )

    # Day 1 had 4 candidates with capacity 2 -> 2 overflow; Day 2 had 2 -> 0 overflow
    assert routing.overflow_count == 2
    day1_reviewed = np.where((days == 1) & (routing.actions == ACTION_HITL_REVIEW))[0]
    assert set(day1_reviewed.tolist()) == {1, 3}  # highest p_fraud: 0.45 and 0.60


def test_aci_adapts_alpha_under_distribution_shift() -> None:
    rng = np.random.default_rng(99)
    p_calib = rng.beta(1.5, 12.0, size=1_000)
    y_calib = rng.binomial(1, p_calib)

    cp = SplitConformalClassifier(class_conditional=False).fit(y_calib, p_calib)

    # Shifted stream: model underestimates fraud probability
    p_stream = rng.beta(1.5, 12.0, size=800)
    y_stream = rng.binomial(1, np.clip(p_stream * 3.5 + 0.15, 0.0, 1.0))

    alpha = 0.10
    static_res = cp.predict_sets(p_stream, alpha=alpha)
    aci_res = AdaptiveConformalClassifier(cp, alpha=alpha, gamma=0.025).run_stream(
        p_stream, y_stream
    )

    # ACI should achieve higher coverage than static split conformal under shift
    assert float(np.mean(aci_res.covered)) > static_res.coverage(y_stream)


def test_compare_strategies_and_drift_simulation() -> None:
    rng = np.random.default_rng(7)
    p_calib = rng.beta(1.5, 10.0, size=500)
    y_calib = rng.binomial(1, p_calib)
    p_test = rng.beta(1.5, 10.0, size=400)
    y_test = rng.binomial(1, p_test)
    days = np.repeat(np.arange(1, 9), 50)

    params = CostParameters()
    cp = SplitConformalClassifier(class_conditional=True).fit(y_calib, p_calib)
    res = cp.predict_sets(p_test, alpha=0.10)

    breakdowns, _ = compare_strategies(
        y_true=y_test,
        p_fraud=p_test,
        prediction_sets=res.prediction_sets,
        day_indices=days,
        params=params,
        daily_capacity=20,
    )
    assert len(breakdowns) == 3

    drift_df = simulate_drift_comparison(
        split_conformal=cp,
        p_test=p_test,
        y_test=y_test,
        day_indices=days,
        params=params,
        alpha=0.10,
        gamma=0.02,
        daily_capacity=20,
    )
    assert len(drift_df) == 8
    assert {"static_coverage", "aci_coverage", "aci_alpha_t"}.issubset(drift_df.columns)


def test_build_rationale_card_returns_top_3() -> None:
    feat_row = pd.Series({col: 1.0 for col in FEATURE_COLUMNS})
    feat_row["amount_try"] = 12_500.0
    feat_row["ip_risk_score"] = 0.82
    shap_row = pd.Series({col: 0.05 for col in FEATURE_COLUMNS})
    shap_row["ip_risk_score"] = 1.45
    shap_row["amount_try"] = 0.90
    shap_row["card_age_days"] = -0.60

    card = build_rationale_card(feat_row, shap_row, top_k=3)
    assert len(card) == 3
    assert card[0].feature == "ip_risk_score"
    assert card[0].direction == "risk_artirici"
    assert card[2].feature == "card_age_days"
    assert card[2].direction == "risk_azaltici"


def test_real_ulb_creditcard_artifacts_end_to_end() -> None:
    """Verify real ULB European Credit Card Fraud benchmark (284,807 tx, OpenML 1597)."""
    from risk_sim.data.real_loader import ULB_FEATURE_LABELS_TR
    from risk_sim.pipeline import load_dataset_artifacts

    calib_df, test_df, shap_df, top_features_df, meta = load_dataset_artifacts("real_creditcard")
    assert meta["n_samples"] == 284_807
    assert meta["test_metrics"]["roc_auc"] > 0.95
    assert top_features_df is not None

    cp = SplitConformalClassifier(class_conditional=True).fit(
        calib_df[TARGET_COLUMN].to_numpy(), calib_df["p_fraud"].to_numpy()
    )
    res = cp.predict_sets(test_df["p_fraud"].to_numpy(), alpha=0.12, alpha_0=0.0003)

    params = CostParameters(
        fraud_loss_try=1_500.0,
        false_positive_cost_try=120.0,
        review_cost_try=15.0,
        analyst_accuracy=0.94,
    )
    breakdowns, _ = compare_strategies(
        y_true=test_df[TARGET_COLUMN].to_numpy(),
        p_fraud=test_df["p_fraud"].to_numpy(),
        prediction_sets=res.prediction_sets,
        day_indices=test_df["day_index"].to_numpy(),
        params=params,
        daily_capacity=40,
    )
    classic_bd, opt_bd, hitl_bd = breakdowns
    assert hitl_bd.total_cost_try < classic_bd.total_cost_try
    assert hitl_bd.total_cost_try < opt_bd.total_cost_try
    assert hitl_bd.fraud_capture_rate > classic_bd.fraud_capture_rate

    # Verify SHAP rationale card builds cleanly on a real ULB transaction
    card = build_rationale_card(
        top_features_df.iloc[0],
        shap_df.iloc[0],
        top_k=3,
        feature_columns=meta["feature_columns"],
        feature_labels=ULB_FEATURE_LABELS_TR,
    )
    assert len(card) == 3
