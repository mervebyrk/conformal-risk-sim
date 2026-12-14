"""Model training, Conformal Prediction, and SHAP explainability."""

from risk_sim.models.conformal import (
    AdaptiveConformalClassifier,
    SplitConformalClassifier,
    encode_prediction_sets,
)
from risk_sim.models.explain import (
    RationaleItem,
    build_rationale_card,
    compute_shap_matrix,
)
from risk_sim.models.trainer import (
    ModelMetrics,
    TrainedBundle,
    compute_ece,
    evaluate_probabilities,
    train_fraud_model,
)

__all__ = [
    "AdaptiveConformalClassifier",
    "ModelMetrics",
    "RationaleItem",
    "SplitConformalClassifier",
    "TrainedBundle",
    "build_rationale_card",
    "compute_ece",
    "compute_shap_matrix",
    "encode_prediction_sets",
    "evaluate_probabilities",
    "train_fraud_model",
]
