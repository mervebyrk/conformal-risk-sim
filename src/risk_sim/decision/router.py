"""3-zone Conformal HITL router with daily analyst capacity constraint."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risk_sim.decision.cost_matrix import (
    ACTION_AUTO_APPROVE,
    ACTION_AUTO_BLOCK,
    ACTION_HITL_REVIEW,
    CostBreakdown,
    CostParameters,
    bayes_optimal_threshold,
    evaluate_binary_threshold,
    evaluate_decisions,
)


@dataclass
class RoutingResult:
    """Routed actions and daily queue diagnostics for Conformal HITL."""

    actions: np.ndarray
    priority_scores: np.ndarray
    overflow_count: int
    daily_queue_stats: pd.DataFrame


def route_conformal_decisions(
    p_fraud: np.ndarray,
    prediction_sets: np.ndarray,
    day_indices: np.ndarray,
    params: CostParameters,
    daily_capacity: int = 50,
) -> RoutingResult:
    """Route conformal prediction sets into 3 zones respecting daily analyst capacity.

    Mapping:
    - ``{0}`` -> ``auto_approve``
    - ``{1}`` -> ``auto_block``
    - ``{0,1}`` -> ``hitl_review`` up to ``daily_capacity`` per day, prioritized by
      expected financial loss ``p_fraud * fraud_loss_try``. Overflow cases fall back
      to the Bayes-optimal threshold ``C_FP / (C_FP + C_FN)``.
    """
    if daily_capacity < 0:
        raise ValueError("daily_capacity must be non-negative.")

    probs = np.clip(np.asarray(p_fraud, dtype=float), 0.0, 1.0)
    sets = np.asarray(prediction_sets, dtype=object)
    days = np.asarray(day_indices)
    n = len(probs)

    actions = np.empty(n, dtype=object)
    actions[sets == "{0}"] = ACTION_AUTO_APPROVE
    actions[sets == "{1}"] = ACTION_AUTO_BLOCK
    uncertain_mask = (sets != "{0}") & (sets != "{1}")
    actions[uncertain_mask] = ACTION_HITL_REVIEW

    # Expected loss prioritizes highest-impact uncertain cases for analyst review
    priority_scores = probs * params.fraud_loss_try
    fallback_threshold = bayes_optimal_threshold(params)

    overflow_total = 0
    daily_rows: list[dict[str, int]] = []

    for day in np.unique(days):
        day_uncertain_idx = np.where((days == day) & uncertain_mask)[0]
        n_candidates = len(day_uncertain_idx)

        if n_candidates > daily_capacity:
            # Sort descending by expected loss
            order = np.argsort(-priority_scores[day_uncertain_idx])
            sorted_idx = day_uncertain_idx[order]
            overflow_idx = sorted_idx[daily_capacity:]
            overflow_total += len(overflow_idx)

            for idx in overflow_idx:
                actions[idx] = (
                    ACTION_AUTO_BLOCK
                    if probs[idx] >= fallback_threshold
                    else ACTION_AUTO_APPROVE
                )
            n_reviewed = daily_capacity
            n_overflow = len(overflow_idx)
        else:
            n_reviewed = n_candidates
            n_overflow = 0

        daily_rows.append(
            {
                "day_index": int(day),
                "candidates": int(n_candidates),
                "reviewed": int(n_reviewed),
                "overflow": int(n_overflow),
            }
        )

    daily_stats = pd.DataFrame(daily_rows)
    return RoutingResult(
        actions=actions,
        priority_scores=priority_scores,
        overflow_count=overflow_total,
        daily_queue_stats=daily_stats,
    )


def compare_strategies(
    y_true: np.ndarray,
    p_fraud: np.ndarray,
    prediction_sets: np.ndarray,
    day_indices: np.ndarray,
    params: CostParameters,
    daily_capacity: int = 50,
) -> tuple[list[CostBreakdown], RoutingResult]:
    """Compare Classic (0.50), Cost-Optimal Threshold, and Conformal HITL strategies."""
    classic = evaluate_binary_threshold(
        y_true=y_true,
        y_prob=p_fraud,
        threshold=0.50,
        params=params,
        strategy_name="Klasik Eşik (0.50)",
    )

    opt_t = bayes_optimal_threshold(params)
    cost_opt = evaluate_binary_threshold(
        y_true=y_true,
        y_prob=p_fraud,
        threshold=opt_t,
        params=params,
        strategy_name=f"Maliyet Optimize Eşik ({opt_t:.2f})",
    )

    routing = route_conformal_decisions(
        p_fraud=p_fraud,
        prediction_sets=prediction_sets,
        day_indices=day_indices,
        params=params,
        daily_capacity=daily_capacity,
    )
    conformal_hitl = evaluate_decisions(
        y_true=y_true,
        actions=routing.actions,
        params=params,
        strategy_name="Conformal HITL (3 Bölgeli)",
    )

    return [classic, cost_opt, conformal_hitl], routing
