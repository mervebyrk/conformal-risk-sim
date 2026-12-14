"""Unit tests for financial cost matrix calculations."""

import numpy as np
import pytest

from risk_sim.decision.cost_matrix import (
    ACTION_AUTO_APPROVE,
    ACTION_AUTO_BLOCK,
    ACTION_HITL_REVIEW,
    CostParameters,
    bayes_optimal_threshold,
    evaluate_binary_threshold,
    evaluate_decisions,
)


def test_bayes_optimal_threshold() -> None:
    params = CostParameters(fraud_loss_try=4_500.0, false_positive_cost_try=500.0)
    assert bayes_optimal_threshold(params) == pytest.approx(0.10)


def test_evaluate_decisions_exact_costs() -> None:
    params = CostParameters(
        fraud_loss_try=1_000.0,
        false_positive_cost_try=200.0,
        review_cost_try=50.0,
        analyst_accuracy=1.0,
    )
    # 0: legit auto-approved (0)
    # 1: fraud auto-approved (FN = 1000)
    # 2: legit auto-blocked (FP = 200)
    # 3: fraud auto-blocked (TP = 0)
    # 4: fraud HITL reviewed (review = 50, caught because accuracy=1.0)
    y_true = np.array([0, 1, 0, 1, 1])
    actions = np.array(
        [
            ACTION_AUTO_APPROVE,
            ACTION_AUTO_APPROVE,
            ACTION_AUTO_BLOCK,
            ACTION_AUTO_BLOCK,
            ACTION_HITL_REVIEW,
        ]
    )

    bd = evaluate_decisions(y_true, actions, params, strategy_name="Test")
    assert bd.fn_cost_try == pytest.approx(1_000.0)
    assert bd.fp_cost_try == pytest.approx(200.0)
    assert bd.review_cost_try == pytest.approx(50.0)
    assert bd.total_cost_try == pytest.approx(1_250.0)
    assert bd.caught_frauds == pytest.approx(2.0)
    assert bd.missed_frauds == pytest.approx(1.0)
    assert bd.hitl_review_count == 1


def test_cost_optimal_beats_or_equals_naive_threshold_on_calibrated_probs() -> None:
    rng = np.random.default_rng(123)
    probs = rng.uniform(0.0, 1.0, size=5_000)
    y_true = rng.binomial(1, probs)
    params = CostParameters(fraud_loss_try=5_000.0, false_positive_cost_try=250.0)

    naive = evaluate_binary_threshold(y_true, probs, 0.50, params, "Naive")
    opt = evaluate_binary_threshold(
        y_true, probs, bayes_optimal_threshold(params), params, "Bayes-Opt"
    )
    assert opt.total_cost_try < naive.total_cost_try


def test_invalid_cost_parameters_raise() -> None:
    with pytest.raises(ValueError):
        CostParameters(fraud_loss_try=-10.0)
    with pytest.raises(ValueError):
        CostParameters(analyst_accuracy=0.2)
