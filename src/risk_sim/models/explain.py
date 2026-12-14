"""SHAP-based Top-3 rationale card generator for Human-in-the-Loop (HITL) analysts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from risk_sim.data.loader import FEATURE_COLUMNS, FEATURE_LABELS_TR


@dataclass(frozen=True)
class RationaleItem:
    """Single human-readable factor explaining why a transaction was flagged."""

    feature: str
    label_tr: str
    value: float
    shap_value: float
    direction: str  # "risk_artirici" | "risk_azaltici"
    summary_tr: str


def compute_shap_matrix(
    model: Any,
    X: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Compute positive-class SHAP values for all rows in ``X``."""
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X[feature_columns])

    # LightGBM binary TreeExplainer may return either a 2D array or [class0, class1]
    if isinstance(raw, list):
        values = np.asarray(raw[1], dtype=float)
    elif getattr(raw, "ndim", 2) == 3:
        values = np.asarray(raw[:, :, 1], dtype=float)
    else:
        values = np.asarray(raw, dtype=float)

    return pd.DataFrame(values, columns=feature_columns, index=X.index)


def _format_value(feature: str, value: float) -> str:
    if feature in {"amount_try", "avg_amount_30d"}:
        return f"{value:,.0f} TL"
    if feature == "Amount":
        return f"{value:,.2f} EUR"
    if feature in {"is_international", "device_change_flag"}:
        return "Evet" if value >= 0.5 else "Hayır"
    if feature == "hour_of_day":
        return f"{int(value):02d}:00"
    if feature in {"ip_risk_score", "merchant_risk_score"}:
        return f"{value:.2f}"
    if feature == "amount_ratio_30d":
        return f"{value:.2f}x"
    if feature == "distance_from_home_km":
        return f"{value:,.1f} km"
    if feature.startswith("V") and feature[1:].isdigit():
        return f"{value:+.2f}"
    return f"{int(round(value))}"


def build_rationale_card(
    feature_row: pd.Series,
    shap_row: pd.Series,
    top_k: int = 3,
    feature_columns: list[str] = FEATURE_COLUMNS,
    feature_labels: dict[str, str] | None = None,
) -> list[RationaleItem]:
    """Extract the top-K SHAP drivers for a single transaction as Turkish analyst bullets."""
    labels_map = feature_labels if feature_labels is not None else FEATURE_LABELS_TR
    contributions = [(feat, float(shap_row[feat])) for feat in feature_columns]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)

    items: list[RationaleItem] = []
    for feat, sv in contributions[:top_k]:
        val = float(feature_row[feat])
        label_tr = labels_map.get(feat, feat)
        val_str = _format_value(feat, val)
        if sv >= 0:
            direction = "risk_artirici"
            summary = f"**{label_tr}** ({val_str}) — fraud riskini **artırıyor** (SHAP: +{sv:.2f})"
        else:
            direction = "risk_azaltici"
            summary = f"**{label_tr}** ({val_str}) — riski **düşürüyor** (SHAP: {sv:.2f})"
        items.append(
            RationaleItem(
                feature=feat,
                label_tr=label_tr,
                value=val,
                shap_value=sv,
                direction=direction,
                summary_tr=summary,
            )
        )
    return items
