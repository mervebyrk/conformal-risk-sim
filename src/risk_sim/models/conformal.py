"""Split Conformal Prediction and Adaptive Conformal Inference (ACI) for binary risk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _conformal_quantile(scores: np.ndarray, alpha: float, is_sorted: bool = False) -> float:
    """Finite-sample conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        return 1.0
    if alpha <= 0.0:
        return float(scores[-1] if is_sorted else np.max(scores))
    if alpha >= 1.0:
        return 0.0
    if is_sorted:
        rank = int(np.ceil((n + 1) * (1.0 - alpha)))
        idx = min(n - 1, max(0, rank - 1))
        return float(scores[idx])
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def encode_prediction_sets(include_0: np.ndarray, include_1: np.ndarray) -> np.ndarray:
    """Encode boolean inclusion masks into canonical string labels: '{0}', '{0,1}', '{1}'."""
    labels = np.empty(len(include_0), dtype=object)
    for i in range(len(include_0)):
        c0 = bool(include_0[i])
        c1 = bool(include_1[i])
        if c0 and not c1:
            labels[i] = "{0}"
        elif c1 and not c0:
            labels[i] = "{1}"
        else:
            # Both included ({0,1}) or empty set (routed conservatively to HITL)
            labels[i] = "{0,1}"
    return labels


@dataclass
class ConformalPredictionResult:
    """Output of a conformal classifier."""

    include_0: np.ndarray
    include_1: np.ndarray
    prediction_sets: np.ndarray
    q0: float
    q1: float

    def coverage(self, y_true: np.ndarray) -> float:
        """Compute empirical coverage P(Y in C(X))."""
        y_true = np.asarray(y_true, dtype=int)
        covered = np.where(y_true == 1, self.include_1, self.include_0)
        return float(np.mean(covered))

    def class_coverage(self, y_true: np.ndarray) -> dict[int, float]:
        """Compute class-conditional empirical coverage for classes 0 and 1."""
        y_true = np.asarray(y_true, dtype=int)
        out: dict[int, float] = {}
        for cls, mask in ((0, self.include_0), (1, self.include_1)):
            idx = y_true == cls
            out[cls] = float(np.mean(mask[idx])) if np.any(idx) else float("nan")
        return out


class SplitConformalClassifier:
    """Binary Split Conformal Predictor supporting marginal and Mondrian calibration.

    Uses nonconformity score s(x, y) = 1 - p_hat(y | x).
    When ``class_conditional=True`` (Mondrian conformal, recommended for imbalanced
    fraud/churn datasets), separate quantiles q_0 and q_1 are calibrated for each class,
    guaranteeing coverage for both legitimate and fraudulent transactions.
    """

    def __init__(self, class_conditional: bool = True) -> None:
        self.class_conditional = class_conditional
        self._scores_all: Optional[np.ndarray] = None
        self._scores_0: Optional[np.ndarray] = None
        self._scores_1: Optional[np.ndarray] = None

    def fit(self, y_calib: np.ndarray, p_calib: np.ndarray) -> "SplitConformalClassifier":
        """Store calibration nonconformity scores from held-out calibration data."""
        y = np.asarray(y_calib, dtype=int)
        p1 = np.clip(np.asarray(p_calib, dtype=float), 0.0, 1.0)
        p_true = np.where(y == 1, p1, 1.0 - p1)
        scores = 1.0 - p_true

        self._scores_all = np.sort(scores)
        self._scores_0 = np.sort(scores[y == 0])
        self._scores_1 = np.sort(scores[y == 1])
        return self

    def quantiles(self, alpha: float, alpha_0: Optional[float] = None) -> tuple[float, float]:
        """Return (q0, q1) nonconformity thresholds for miscoverage levels.

        When ``class_conditional=True``, ``alpha_0`` controls the legitimate-class
        false auto-block rate P(0 not in C(X) | Y=0) <= alpha_0, while ``alpha``
        controls the fraud-class miss rate P(1 not in C(X) | Y=1) <= alpha.
        Defaults to symmetric ``alpha_0 = alpha`` when omitted.
        """
        if self._scores_all is None or self._scores_0 is None or self._scores_1 is None:
            raise RuntimeError("SplitConformalClassifier must be fitted before calling quantiles().")
        if self.class_conditional:
            a0 = alpha if alpha_0 is None else alpha_0
            q0 = _conformal_quantile(self._scores_0, a0, is_sorted=True)
            q1 = _conformal_quantile(self._scores_1, alpha, is_sorted=True)
            return q0, q1
        q = _conformal_quantile(self._scores_all, alpha, is_sorted=True)
        return q, q

    def predict_sets(
        self,
        p_test: np.ndarray,
        alpha: float = 0.10,
        alpha_0: Optional[float] = None,
    ) -> ConformalPredictionResult:
        """Produce 3-zone conformal prediction sets for probabilities ``p_test``."""
        p1 = np.clip(np.asarray(p_test, dtype=float), 0.0, 1.0)
        q0, q1 = self.quantiles(alpha, alpha_0=alpha_0)

        # s(x, 0) = p1 <= q0  |  s(x, 1) = 1 - p1 <= q1
        include_0 = p1 <= q0
        include_1 = (1.0 - p1) <= q1
        sets = encode_prediction_sets(include_0, include_1)
        return ConformalPredictionResult(
            include_0=include_0,
            include_1=include_1,
            prediction_sets=sets,
            q0=q0,
            q1=q1,
        )


@dataclass
class ACIReplayResult:
    """Step-by-step trace of Adaptive Conformal Inference (ACI) on a stream."""

    include_0: np.ndarray
    include_1: np.ndarray
    prediction_sets: np.ndarray
    alphas_t: np.ndarray
    covered: np.ndarray


class AdaptiveConformalClassifier:
    """Adaptive Conformal Inference (ACI, Gibbs & Candès 2021) for distribution shift.

    Maintains an online miscoverage level ``alpha_t`` updated after each observed
    transaction:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0, 1)
    where err_t = 1 if y_t not in C_t(x_t) else 0.
    """

    def __init__(
        self,
        base_conformal: SplitConformalClassifier,
        alpha: float = 0.10,
        gamma: float = 0.015,
    ) -> None:
        self.base_conformal = base_conformal
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def run_stream(self, p_stream: np.ndarray, y_stream: np.ndarray) -> ACIReplayResult:
        """Run online ACI over a chronologically ordered stream of predictions and labels."""
        p1 = np.clip(np.asarray(p_stream, dtype=float), 0.0, 1.0)
        y = np.asarray(y_stream, dtype=int)
        n = len(p1)

        include_0 = np.zeros(n, dtype=bool)
        include_1 = np.zeros(n, dtype=bool)
        alphas_t = np.zeros(n, dtype=float)
        covered = np.zeros(n, dtype=bool)

        alpha_t = self.alpha
        for t in range(n):
            alphas_t[t] = alpha_t
            q0, q1 = self.base_conformal.quantiles(alpha_t)
            c0 = bool(p1[t] <= q0)
            c1 = bool((1.0 - p1[t]) <= q1)
            include_0[t] = c0
            include_1[t] = c1

            is_cov = c1 if y[t] == 1 else c0
            covered[t] = is_cov
            err_t = 0.0 if is_cov else 1.0
            alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - err_t), 0.001, 0.999))

        sets = encode_prediction_sets(include_0, include_1)
        return ACIReplayResult(
            include_0=include_0,
            include_1=include_1,
            prediction_sets=sets,
            alphas_t=alphas_t,
            covered=covered,
        )
