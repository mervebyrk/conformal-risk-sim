"""Financial cost matrix calculator for fraud/churn risk decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_AUTO_APPROVE = "auto_approve"
ACTION_HITL_REVIEW = "hitl_review"
ACTION_AUTO_BLOCK = "auto_block"


@dataclass(frozen=True)
class CostParameters:
    """Business cost assumptions in TRY (TL)."""

    fraud_loss_try: float = 4_500.0
    false_positive_cost_try: float = 350.0
    review_cost_try: float = 45.0
    analyst_accuracy: float = 0.94

    def __post_init__(self) -> None:
        if self.fraud_loss_try < 0 or self.false_positive_cost_try < 0 or self.review_cost_try < 0:
            raise ValueError("Cost parameters must be non-negative.")
        if not (0.5 <= self.analyst_accuracy <= 1.0):
            raise ValueError("analyst_accuracy must be in [0.5, 1.0].")


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed financial and operational breakdown for a decision strategy."""

    strategy_name: str
    total_cost_try: float
    fn_cost_try: float
    fp_cost_try: float
    review_cost_try: float
    auto_approve_count: int
    hitl_review_count: int
    auto_block_count: int
    caught_frauds: float
    missed_frauds: float
    false_blocks: float
    total_frauds: int
    total_transactions: int

    @property
    def cost_per_tx_try(self) -> float:
        return self.total_cost_try / max(self.total_transactions, 1)

    @property
    def fraud_capture_rate(self) -> float:
        return self.caught_frauds / max(self.total_frauds, 1)


def bayes_optimal_threshold(params: CostParameters) -> float:
    """Return Bayes-optimal binary probability threshold C_FP / (C_FP + C_FN)."""
    denom = params.false_positive_cost_try + params.fraud_loss_try
    if denom <= 0:
        return 0.5
    return float(params.false_positive_cost_try / denom)


def evaluate_decisions(
    y_true: np.ndarray,
    actions: np.ndarray,
    params: CostParameters,
    strategy_name: str = "Strategy",
) -> CostBreakdown:
    """Evaluate total financial cost and operational counts for 3-zone actions."""
    y = np.asarray(y_true, dtype=int)
    act = np.asarray(actions, dtype=object)

    approve_mask = act == ACTION_AUTO_APPROVE
    review_mask = act == ACTION_HITL_REVIEW
    block_mask = act == ACTION_AUTO_BLOCK

    fraud_mask = y == 1
    legit_mask = y == 0

    # Auto-approve misses any fraud (FN)
    fn_auto = int(np.sum(approve_mask & fraud_mask))
    # Auto-block incurs FP on legitimate transactions
    fp_auto = int(np.sum(block_mask & legit_mask))
    tp_auto = int(np.sum(block_mask & fraud_mask))

    # HITL review: incurs review_cost_try per case, plus expected residual error
    n_review = int(np.sum(review_mask))
    review_frauds = int(np.sum(review_mask & fraud_mask))
    review_legit = int(np.sum(review_mask & legit_mask))

    residual_error = 1.0 - params.analyst_accuracy
    fn_review = review_frauds * residual_error
    fp_review = review_legit * residual_error
    tp_review = review_frauds * params.analyst_accuracy

    fn_cost = (fn_auto + fn_review) * params.fraud_loss_try
    fp_cost = (fp_auto + fp_review) * params.false_positive_cost_try
    review_cost = n_review * params.review_cost_try
    total_cost = fn_cost + fp_cost + review_cost

    return CostBreakdown(
        strategy_name=strategy_name,
        total_cost_try=float(total_cost),
        fn_cost_try=float(fn_cost),
        fp_cost_try=float(fp_cost),
        review_cost_try=float(review_cost),
        auto_approve_count=int(np.sum(approve_mask)),
        hitl_review_count=n_review,
        auto_block_count=int(np.sum(block_mask)),
        caught_frauds=float(tp_auto + tp_review),
        missed_frauds=float(fn_auto + fn_review),
        false_blocks=float(fp_auto + fp_review),
        total_frauds=int(np.sum(fraud_mask)),
        total_transactions=len(y),
    )


def evaluate_binary_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    params: CostParameters,
    strategy_name: str,
) -> CostBreakdown:
    """Evaluate a classic 2-zone binary threshold policy (no HITL queue)."""
    probs = np.asarray(y_prob, dtype=float)
    actions = np.where(probs >= threshold, ACTION_AUTO_BLOCK, ACTION_AUTO_APPROVE)
    return evaluate_decisions(y_true, actions, params, strategy_name=strategy_name)
