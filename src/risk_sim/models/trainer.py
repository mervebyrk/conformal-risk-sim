"""Model training and probability calibration evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from risk_sim.data.loader import FEATURE_COLUMNS, TARGET_COLUMN, TemporalSplit

try:
    from lightgbm import LGBMClassifier as _LGBMClassifier
except (ImportError, OSError):
    _LGBMClassifier = None


@dataclass(frozen=True)
class ModelMetrics:
    """Classification and calibration metrics for a split."""

    roc_auc: float
    pr_auc: float
    brier_score: float
    ece: float
    base_rate: float


@dataclass
class TrainedBundle:
    """Trained model artifact with feature metadata and split metrics."""

    model: Any
    feature_columns: list[str]
    calib_metrics: ModelMetrics
    test_metrics: ModelMetrics

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return positive-class probabilities P(Y=1 | X)."""
        return np.asarray(self.model.predict_proba(X[self.feature_columns])[:, 1], dtype=float)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TrainedBundle":
        return joblib.load(path)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(y_prob[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_probabilities(y_true: np.ndarray, y_prob: np.ndarray) -> ModelMetrics:
    """Evaluate discrimination and calibration of predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return ModelMetrics(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        brier_score=float(brier_score_loss(y_true, y_prob)),
        ece=compute_ece(y_true, y_prob),
        base_rate=float(np.mean(y_true)),
    )


def train_fraud_model(
    split: TemporalSplit,
    feature_columns: list[str] = FEATURE_COLUMNS,
    random_state: int = 42,
) -> TrainedBundle:
    """Train a LightGBM classifier strictly on ``split.train`` without leakage.

    Calibration and test sets are never used during model fitting.
    """
    X_train = split.train[feature_columns]
    y_train = split.train[TARGET_COLUMN].astype(int)

    if _LGBMClassifier is not None:
        model: Any = _LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=random_state,
            verbosity=-1,
            n_jobs=1,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=220,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=35,
            l2_regularization=1.0,
            random_state=random_state,
        )
    model.fit(X_train, y_train)

    p_calib = model.predict_proba(split.calibration[feature_columns])[:, 1]
    p_test = model.predict_proba(split.test[feature_columns])[:, 1]

    calib_metrics = evaluate_probabilities(split.calibration[TARGET_COLUMN].to_numpy(), p_calib)
    test_metrics = evaluate_probabilities(split.test[TARGET_COLUMN].to_numpy(), p_test)

    return TrainedBundle(
        model=model,
        feature_columns=list(feature_columns),
        calib_metrics=calib_metrics,
        test_metrics=test_metrics,
    )
