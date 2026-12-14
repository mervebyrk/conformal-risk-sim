"""Temporal fraud dataset generator, loader, and leak-free time-based splitter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

TIME_COLUMN = "transaction_dt"
TARGET_COLUMN = "is_fraud"
ID_COLUMN = "transaction_id"
ENTITY_COLUMN = "customer_id"

FEATURE_COLUMNS: list[str] = [
    "amount_try",
    "tx_count_1h",
    "tx_count_24h",
    "avg_amount_30d",
    "amount_ratio_30d",
    "hour_of_day",
    "is_international",
    "device_change_flag",
    "ip_risk_score",
    "merchant_risk_score",
    "card_age_days",
    "distance_from_home_km",
]

FEATURE_LABELS_TR: dict[str, str] = {
    "amount_try": "İşlem Tutarı (TL)",
    "tx_count_1h": "Son 1 Saatteki İşlem Sayısı",
    "tx_count_24h": "Son 24 Saatteki İşlem Sayısı",
    "avg_amount_30d": "30 Günlük Ortalama Tutar (TL)",
    "amount_ratio_30d": "Tutar / 30 Günlük Ortalama Oranı",
    "hour_of_day": "İşlem Saati",
    "is_international": "Yurt Dışı İşlem",
    "device_change_flag": "Yeni / Farklı Cihaz Kullanımı",
    "ip_risk_score": "IP Risk Skoru",
    "merchant_risk_score": "Üye İşyeri Risk Skoru",
    "card_age_days": "Kart Yaşı (Gün)",
    "distance_from_home_km": "Kayıtlı Adresten Uzaklık (km)",
}


@dataclass(frozen=True)
class TemporalSplit:
    """Chronological train / calibration / test split."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame

    def feature_target(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype(int).copy()


def generate_fraud_dataset(
    n_samples: int = 12_000,
    n_days: int = 90,
    drift_start_frac: float = 0.85,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic time-stamped banking/fintech fraud dataset.

    Designed for temporal train/calibration/test evaluation and concept drift replay:
    - Features follow realistic fintech distributions (skewed TRY amounts, velocity,
      device/IP/merchant risk signals, geolocation distance).
    - No single feature leaks the target (univariate AUCs stay well below 0.90).
    - After ``drift_start_frac`` of the timeline (second half of test replay),
      concept drift occurs: fraudsters shift toward smaller rapid transactions
      and higher device/IP evasion, increasing miscalibration for static conformal
      predictors while Adaptive Conformal Inference (ACI) recovers coverage.
    """
    rng = np.random.default_rng(random_state)

    # Strictly increasing timestamps across n_days
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    seconds_span = n_days * 86_400
    offsets = np.sort(rng.uniform(0, seconds_span, size=n_samples))
    timestamps = start_ts + pd.to_timedelta(offsets, unit="s")
    time_frac = offsets / seconds_span

    # Base customer and transaction features (stationary P(X) to keep temporal split clean)
    avg_amount_30d = np.round(rng.lognormal(mean=6.6, sigma=0.75, size=n_samples), 2)
    avg_amount_30d = np.clip(avg_amount_30d, 100.0, 25_000.0)

    amount_multiplier = rng.lognormal(mean=0.0, sigma=0.65, size=n_samples)
    amount_try = np.round(np.clip(avg_amount_30d * amount_multiplier, 25.0, 75_000.0), 2)
    amount_ratio_30d = np.round(amount_try / np.maximum(avg_amount_30d, 1.0), 3)

    tx_count_1h = rng.poisson(lam=1.1, size=n_samples)
    tx_count_24h = tx_count_1h + rng.poisson(lam=2.8, size=n_samples)

    hour_of_day = timestamps.hour.to_numpy(dtype=int)
    is_night = ((hour_of_day >= 0) & (hour_of_day <= 5)).astype(float)

    is_international = rng.binomial(1, 0.14, size=n_samples)
    device_change_flag = rng.binomial(1, 0.16, size=n_samples)
    ip_risk_score = np.round(rng.beta(a=2.0, b=6.0, size=n_samples), 4)
    merchant_risk_score = np.round(rng.beta(a=1.8, b=5.5, size=n_samples), 4)
    card_age_days = rng.integers(5, 1800, size=n_samples)
    distance_from_home_km = np.round(
        np.clip(rng.exponential(scale=18.0, size=n_samples) + is_international * 450.0, 0.0, 5000.0),
        1,
    )

    # Pre-drift log-odds of fraud (~5-6% base rate)
    log_odds_base = (
        -5.15
        + 0.55 * np.log1p(amount_ratio_30d)
        + 0.38 * np.minimum(tx_count_1h, 8)
        + 0.10 * np.minimum(tx_count_24h, 20)
        + 0.75 * is_night
        + 1.05 * is_international
        + 1.20 * device_change_flag
        + 2.40 * ip_risk_score
        + 2.15 * merchant_risk_score
        - 0.00055 * card_age_days
        + 0.0012 * np.minimum(distance_from_home_km, 1000.0)
        + 0.45 * (device_change_flag * is_international)
        + rng.normal(0.0, 0.45, size=n_samples)
    )

    # Concept drift regime in the tail of the test period:
    # Fraudsters pivot to high-velocity domestic micro/medium attacks & new cards
    drift_strength = np.clip((time_frac - drift_start_frac) / (1.0 - drift_start_frac), 0.0, 1.0)
    drift_delta = drift_strength * (
        0.95
        + 0.55 * np.minimum(tx_count_1h, 6)
        + 1.35 * device_change_flag
        + 1.15 * (card_age_days < 180).astype(float)
        - 0.70 * is_international
        + 0.90 * (ip_risk_score > 0.35).astype(float)
    )

    fraud_prob = 1.0 / (1.0 + np.exp(-(log_odds_base + drift_delta)))
    is_fraud = rng.binomial(1, fraud_prob).astype(int)

    # Disjoint customer IDs per temporal bucket prevent entity leakage across splits
    # while preserving realistic within-period repeat customers.
    n_train = int(n_samples * 0.60)
    n_calib = int(n_samples * 0.20)
    customer_ids = np.empty(n_samples, dtype=object)
    customer_ids[:n_train] = [
        f"CUST_TR_{cid:05d}" for cid in rng.integers(1, max(n_train // 3, 2), size=n_train)
    ]
    customer_ids[n_train : n_train + n_calib] = [
        f"CUST_CA_{cid:05d}" for cid in rng.integers(1, max(n_calib // 3, 2), size=n_calib)
    ]
    n_test = n_samples - n_train - n_calib
    customer_ids[n_train + n_calib :] = [
        f"CUST_TE_{cid:05d}" for cid in rng.integers(1, max(n_test // 3, 2), size=n_test)
    ]

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"TX_{i:06d}" for i in range(n_samples)],
            ENTITY_COLUMN: customer_ids,
            TIME_COLUMN: timestamps,
            "day_index": (offsets // 86_400).astype(int),
            "amount_try": amount_try,
            "tx_count_1h": tx_count_1h,
            "tx_count_24h": tx_count_24h,
            "avg_amount_30d": avg_amount_30d,
            "amount_ratio_30d": amount_ratio_30d,
            "hour_of_day": hour_of_day,
            "is_international": is_international,
            "device_change_flag": device_change_flag,
            "ip_risk_score": ip_risk_score,
            "merchant_risk_score": merchant_risk_score,
            "card_age_days": card_age_days,
            "distance_from_home_km": distance_from_home_km,
            TARGET_COLUMN: is_fraud,
        }
    )
    return df


def temporal_train_calib_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    calib_frac: float = 0.20,
    time_col: str = TIME_COLUMN,
    embargo_minutes: int = 0,
) -> TemporalSplit:
    """Split a dataframe strictly by time into train, calibration, and test sets.

    Ensures ``train[time_col].max() < calibration[time_col].min()`` and
    ``calibration[time_col].max() < test[time_col].min()``.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < calib_frac < 1.0):
        raise ValueError("train_frac and calib_frac must be between 0 and 1.")
    if train_frac + calib_frac >= 1.0:
        raise ValueError("train_frac + calib_frac must be strictly less than 1.0.")

    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    calib_end = int(n * (train_frac + calib_frac))

    train_df = ordered.iloc[:train_end].copy()
    calib_df = ordered.iloc[train_end:calib_end].copy()
    test_df = ordered.iloc[calib_end:].copy()

    if embargo_minutes > 0:
        gap = pd.Timedelta(minutes=embargo_minutes)
        train_max = train_df[time_col].max()
        calib_df = calib_df[calib_df[time_col] >= train_max + gap].copy()
        calib_max = calib_df[time_col].max()
        test_df = test_df[test_df[time_col] >= calib_max + gap].copy()

    return TemporalSplit(
        train=train_df.reset_index(drop=True),
        calibration=calib_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def load_or_generate_dataset(
    path: Optional[Path] = None,
    n_samples: int = 12_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load dataset from parquet if available, otherwise generate deterministically."""
    if path is not None and path.exists():
        return pd.read_parquet(path)
    return generate_fraud_dataset(n_samples=n_samples, random_state=random_state)
