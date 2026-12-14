"""End-to-end training & artifact builder for fast Streamlit demo replay."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from risk_sim.data.loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_fraud_dataset,
    temporal_train_calib_test_split,
)
from risk_sim.models.explain import compute_shap_matrix
from risk_sim.models.trainer import train_fraud_model

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def build_demo_artifacts(
    output_dir: Path = DEFAULT_ARTIFACT_DIR,
    n_samples: int = 12_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate temporal fraud data, train LightGBM, compute SHAP, and save parquet artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_fraud_dataset(n_samples=n_samples, random_state=random_state)
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)
    bundle = train_fraud_model(split, feature_columns=FEATURE_COLUMNS, random_state=random_state)

    calib_df = split.calibration.copy()
    calib_df["p_fraud"] = bundle.predict_proba(calib_df)

    test_df = split.test.copy()
    test_df["p_fraud"] = bundle.predict_proba(test_df)

    shap_df = compute_shap_matrix(bundle.model, test_df, feature_columns=FEATURE_COLUMNS)
    shap_df.insert(0, "transaction_id", test_df["transaction_id"].to_numpy())

    calib_df.to_parquet(output_dir / "calib_predictions.parquet", index=False)
    test_df.to_parquet(output_dir / "test_predictions.parquet", index=False)
    shap_df.to_parquet(output_dir / "test_shap.parquet", index=False)

    metadata = {
        "n_samples": n_samples,
        "n_train": len(split.train),
        "n_calib": len(calib_df),
        "n_test": len(test_df),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "calib_metrics": asdict(bundle.calib_metrics),
        "test_metrics": asdict(bundle.test_metrics),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def load_demo_artifacts(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load precomputed calibration/test predictions, SHAP values, and metadata."""
    calib_path = artifact_dir / "calib_predictions.parquet"
    test_path = artifact_dir / "test_predictions.parquet"
    shap_path = artifact_dir / "test_shap.parquet"
    meta_path = artifact_dir / "metadata.json"

    if not (calib_path.exists() and test_path.exists() and shap_path.exists() and meta_path.exists()):
        build_demo_artifacts(output_dir=artifact_dir)

    calib_df = pd.read_parquet(calib_path)
    test_df = pd.read_parquet(test_path)
    shap_df = pd.read_parquet(shap_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return calib_df, test_df, shap_df, metadata


if __name__ == "__main__":
    meta = build_demo_artifacts()
    print(json.dumps(meta, indent=2, ensure_ascii=False))
