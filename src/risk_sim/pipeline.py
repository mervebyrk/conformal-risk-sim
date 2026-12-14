"""End-to-end training & artifact builders for both real and synthetic datasets."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from risk_sim.data.loader import (
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
    generate_fraud_dataset,
    temporal_train_calib_test_split,
)
from risk_sim.data.real_loader import (
    ULB_FEATURE_COLUMNS,
    load_ulb_creditcard_dataset,
)
from risk_sim.models.explain import compute_shap_matrix
from risk_sim.models.trainer import train_fraud_model

REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_ARTIFACT_DIR = REPO_DATA_DIR / "sample"
REAL_CREDITCARD_DIR = REPO_DATA_DIR / "real_creditcard"


def build_demo_artifacts(
    output_dir: Path = DEFAULT_ARTIFACT_DIR,
    n_samples: int = 12_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate 90-day drift fintech data, train model, compute SHAP, and save parquet artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_fraud_dataset(n_samples=n_samples, random_state=random_state)
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)
    bundle = train_fraud_model(split, feature_columns=FEATURE_COLUMNS, random_state=random_state)

    calib_df = split.calibration.copy()
    calib_df["p_fraud"] = bundle.predict_proba(calib_df)

    test_df = split.test.copy()
    test_df["p_fraud"] = bundle.predict_proba(test_df)

    shap_df = compute_shap_matrix(bundle.model, test_df, feature_columns=FEATURE_COLUMNS)
    shap_df.insert(0, ID_COLUMN, test_df[ID_COLUMN].to_numpy())

    calib_df.to_parquet(output_dir / "calib_predictions.parquet", index=False)
    test_df.to_parquet(output_dir / "test_predictions.parquet", index=False)
    shap_df.to_parquet(output_dir / "test_shap.parquet", index=False)

    metadata = {
        "dataset_key": "synthetic_drift",
        "dataset_name": "90 Günlük Fintek Concept Drift Senaryosu (Sentetik)",
        "currency": "TL",
        "time_unit_label": "Test Günü",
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


def build_real_creditcard_artifacts(
    output_dir: Path = REAL_CREDITCARD_DIR,
    top_shap_rows: int = 1_500,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train on the real ULB European Credit Card Fraud dataset (284,807 tx, OpenML 1597).

    Saves 100% of real calibration (~56.9k) and test (~56.9k) predictions in compact
    parquet format, plus exact SHAP values for the top ``top_shap_rows`` highest-risk
    test transactions (covering all HITL review candidates) so the repository stays
    lightweight (~1.5 MB).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_ulb_creditcard_dataset()
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)
    bundle = train_fraud_model(
        split, feature_columns=ULB_FEATURE_COLUMNS, random_state=random_state
    )

    p_calib = bundle.predict_proba(split.calibration)
    p_test = bundle.predict_proba(split.test)

    # Compact calibration predictions (all 56,961 real rows)
    calib_compact = pd.DataFrame(
        {
            ID_COLUMN: split.calibration[ID_COLUMN].to_numpy(),
            TIME_COLUMN: split.calibration[TIME_COLUMN].to_numpy(),
            "day_index": split.calibration["day_index"].to_numpy(),
            TARGET_COLUMN: split.calibration[TARGET_COLUMN].astype(int).to_numpy(),
            "p_fraud": p_calib.astype("float32"),
        }
    )

    # Compact test predictions (all 56,962 real rows)
    test_compact = pd.DataFrame(
        {
            ID_COLUMN: split.test[ID_COLUMN].to_numpy(),
            TIME_COLUMN: split.test[TIME_COLUMN].to_numpy(),
            "day_index": split.test["day_index"].to_numpy(),
            "amount_try": split.test["amount_try"].astype("float32").to_numpy(),
            TARGET_COLUMN: split.test[TARGET_COLUMN].astype(int).to_numpy(),
            "p_fraud": p_test.astype("float32"),
        }
    )

    # Precompute exact SHAP + feature values for top riskiest test rows (all HITL candidates)
    test_with_p = split.test.copy()
    test_with_p["p_fraud"] = p_test
    top_df = (
        test_with_p.sort_values("p_fraud", ascending=False)
        .head(top_shap_rows)
        .reset_index(drop=True)
    )

    shap_df = compute_shap_matrix(bundle.model, top_df, feature_columns=ULB_FEATURE_COLUMNS)
    shap_df = shap_df.astype("float32")
    shap_df.insert(0, ID_COLUMN, top_df[ID_COLUMN].to_numpy())

    top_features_df = top_df[[ID_COLUMN, *ULB_FEATURE_COLUMNS]].copy()
    for col in ULB_FEATURE_COLUMNS:
        top_features_df[col] = top_features_df[col].astype("float32")

    calib_compact.to_parquet(output_dir / "calib_predictions.parquet", index=False)
    test_compact.to_parquet(output_dir / "test_predictions.parquet", index=False)
    shap_df.to_parquet(output_dir / "test_shap.parquet", index=False)
    top_features_df.to_parquet(output_dir / "test_features_top.parquet", index=False)

    metadata = {
        "dataset_key": "real_creditcard",
        "dataset_name": "ULB European Credit Card Fraud (Gerçek Veri — OpenML 1597)",
        "source_url": "https://www.openml.org/d/1597",
        "currency": "EUR",
        "time_unit_label": "Test Saati",
        "n_samples": len(df),
        "n_train": len(split.train),
        "n_calib": len(calib_compact),
        "n_test": len(test_compact),
        "n_test_frauds": int(test_compact[TARGET_COLUMN].sum()),
        "top_shap_rows": len(shap_df),
        "feature_columns": ULB_FEATURE_COLUMNS,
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


def load_dataset_artifacts(
    dataset_key: str = "real_creditcard",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    """Load precomputed artifacts for either ``real_creditcard`` or ``synthetic_drift``."""
    if dataset_key == "real_creditcard":
        artifact_dir = REAL_CREDITCARD_DIR
        calib_df, test_df, shap_df, metadata = load_demo_artifacts(artifact_dir=artifact_dir)
        top_feat_path = artifact_dir / "test_features_top.parquet"
        top_features_df = pd.read_parquet(top_feat_path) if top_feat_path.exists() else None
        return calib_df, test_df, shap_df, top_features_df, metadata

    calib_df, test_df, shap_df, metadata = load_demo_artifacts(artifact_dir=DEFAULT_ARTIFACT_DIR)
    return calib_df, test_df, shap_df, None, metadata


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target in {"all", "synthetic"}:
        print("=== Building synthetic drift artifacts ===")
        print(json.dumps(build_demo_artifacts(), indent=2, ensure_ascii=False))
    if target in {"all", "real"}:
        print("=== Building real ULB Credit Card Fraud artifacts ===")
        print(json.dumps(build_real_creditcard_artifacts(), indent=2, ensure_ascii=False))
