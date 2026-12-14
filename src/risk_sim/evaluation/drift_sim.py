"""Time-windowed concept drift replay comparing Split Conformal vs. ACI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from risk_sim.decision.cost_matrix import CostParameters, evaluate_decisions
from risk_sim.decision.router import route_conformal_decisions
from risk_sim.models.conformal import (
    AdaptiveConformalClassifier,
    SplitConformalClassifier,
)


def simulate_drift_comparison(
    split_conformal: SplitConformalClassifier,
    p_test: np.ndarray,
    y_test: np.ndarray,
    day_indices: np.ndarray,
    params: CostParameters,
    alpha: float = 0.10,
    gamma: float = 0.02,
    daily_capacity: int = 50,
) -> pd.DataFrame:
    """Compare Static Split Conformal vs. Adaptive Conformal Inference (ACI) over time.

    Returns a daily summary DataFrame with empirical coverage, fraud coverage,
    HITL review volume, dynamic alpha_t, and net daily cost for both methods.
    """
    y = np.asarray(y_test, dtype=int)
    p = np.asarray(p_test, dtype=float)
    days = np.asarray(day_indices, dtype=int)

    static_res = split_conformal.predict_sets(p, alpha=alpha)
    static_covered = np.where(y == 1, static_res.include_1, static_res.include_0)
    static_routing = route_conformal_decisions(
        p_fraud=p,
        prediction_sets=static_res.prediction_sets,
        day_indices=days,
        params=params,
        daily_capacity=daily_capacity,
    )

    aci = AdaptiveConformalClassifier(
        base_conformal=split_conformal,
        alpha=alpha,
        gamma=gamma,
    )
    aci_res = aci.run_stream(p_stream=p, y_stream=y)
    aci_routing = route_conformal_decisions(
        p_fraud=p,
        prediction_sets=aci_res.prediction_sets,
        day_indices=days,
        params=params,
        daily_capacity=daily_capacity,
    )

    rows: list[dict[str, float]] = []
    for day in np.unique(days):
        mask = days == day
        y_d = y[mask]
        fraud_mask = y_d == 1

        static_day_cov = float(np.mean(static_covered[mask]))
        aci_day_cov = float(np.mean(aci_res.covered[mask]))

        static_fraud_cov = (
            float(np.mean(static_res.include_1[mask][fraud_mask]))
            if np.any(fraud_mask)
            else float("nan")
        )
        aci_fraud_cov = (
            float(np.mean(aci_res.include_1[mask][fraud_mask]))
            if np.any(fraud_mask)
            else float("nan")
        )

        static_hitl_rate = float(np.mean(static_res.prediction_sets[mask] == "{0,1}"))
        aci_hitl_rate = float(np.mean(aci_res.prediction_sets[mask] == "{0,1}"))

        static_cost = evaluate_decisions(
            y_d, static_routing.actions[mask], params, strategy_name="Static"
        ).total_cost_try
        aci_cost = evaluate_decisions(
            y_d, aci_routing.actions[mask], params, strategy_name="ACI"
        ).total_cost_try

        rows.append(
            {
                "day_index": int(day),
                "n_tx": int(np.sum(mask)),
                "fraud_rate": float(np.mean(y_d)),
                "target_coverage": 1.0 - alpha,
                "static_coverage": static_day_cov,
                "aci_coverage": aci_day_cov,
                "static_fraud_coverage": static_fraud_cov,
                "aci_fraud_coverage": aci_fraud_cov,
                "static_hitl_rate": static_hitl_rate,
                "aci_hitl_rate": aci_hitl_rate,
                "aci_alpha_t": float(np.mean(aci_res.alphas_t[mask])),
                "static_cost_try": static_cost,
                "aci_cost_try": aci_cost,
            }
        )

    df = pd.DataFrame(rows)
    df["static_rolling_cov"] = df["static_coverage"].rolling(3, min_periods=1).mean()
    df["aci_rolling_cov"] = df["aci_coverage"].rolling(3, min_periods=1).mean()
    return df
