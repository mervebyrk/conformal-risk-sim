"""Data & code leakage gate powered by ml-leakcheck (dogfooding)."""

from pathlib import Path

from ml_leakcheck import assert_no_code_leakage, check_leakage

from risk_sim.data.loader import (
    ENTITY_COLUMN,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    generate_fraud_dataset,
    temporal_train_calib_test_split,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_temporal_split_train_calib_no_leakage() -> None:
    """Verify train -> calibration temporal split passes all ml-leakcheck checks."""
    df = generate_fraud_dataset(n_samples=6_000, random_state=42)
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)

    cols = [ENTITY_COLUMN, TIME_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    report = check_leakage(
        train=split.train[cols],
        test=split.calibration[cols],
        target=TARGET_COLUMN,
        time_col=TIME_COLUMN,
        entity_col=ENTITY_COLUMN,
        adversarial_auc_threshold=0.60,
    )
    assert report.passed, report.to_markdown()


def test_temporal_split_train_test_no_leakage() -> None:
    """Verify train -> test temporal split passes all ml-leakcheck checks."""
    df = generate_fraud_dataset(n_samples=6_000, random_state=42)
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)

    cols = [ENTITY_COLUMN, TIME_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    report = check_leakage(
        train=split.train[cols],
        test=split.test[cols],
        target=TARGET_COLUMN,
        time_col=TIME_COLUMN,
        entity_col=ENTITY_COLUMN,
        adversarial_auc_threshold=0.60,
    )
    assert report.passed, report.to_markdown()


def test_strict_chronological_ordering() -> None:
    """Verify strict non-overlapping chronological boundaries across all three splits."""
    df = generate_fraud_dataset(n_samples=3_000, random_state=7)
    split = temporal_train_calib_test_split(df, train_frac=0.60, calib_frac=0.20)

    assert split.train[TIME_COLUMN].max() < split.calibration[TIME_COLUMN].min()
    assert split.calibration[TIME_COLUMN].max() < split.test[TIME_COLUMN].min()


def test_source_code_no_static_leakage() -> None:
    """Run ml-leakcheck AST static scanner across all src/risk_sim Python modules."""
    src_dir = REPO_ROOT / "src" / "risk_sim"
    for py_file in sorted(src_dir.rglob("*.py")):
        assert_no_code_leakage(str(py_file))


def test_real_ulb_artifacts_temporal_integrity() -> None:
    """Verify strict chronological separation and zero ID overlap on real ULB artifacts."""
    from risk_sim.pipeline import load_dataset_artifacts

    calib_df, test_df, _, _, _ = load_dataset_artifacts("real_creditcard")
    assert calib_df[TIME_COLUMN].max() < test_df[TIME_COLUMN].min()
    assert set(calib_df["transaction_id"]).isdisjoint(set(test_df["transaction_id"]))
