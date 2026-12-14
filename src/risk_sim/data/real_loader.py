"""Real-world ULB European Credit Card Fraud dataset loader (OpenML ID 1597)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from risk_sim.data.loader import ID_COLUMN, TARGET_COLUMN, TIME_COLUMN

ULB_OPENML_ID = 1597

ULB_FEATURE_COLUMNS: list[str] = ["Amount"] + [f"V{i}" for i in range(1, 29)]

ULB_FEATURE_LABELS_TR: dict[str, str] = {
    "Amount": "İşlem Tutarı (EUR)",
    **{f"V{i}": f"Anonim PCA Bileşeni V{i}" for i in range(1, 29)},
}


def load_ulb_creditcard_dataset(
    data_home: Optional[Path] = None,
) -> pd.DataFrame:
    """Download and normalize the real ULB Credit Card Fraud dataset (OpenML 1597).

    Contains 284,807 real European cardholder transactions over 48 hours (Sept 2013),
    with 492 real frauds (~0.172% base rate).

    Reference:
        Dal Pozzolo et al. (2015), IEEE SSCI — Worldline & MLG-ULB.
    """
    bunch = fetch_openml(
        data_id=ULB_OPENML_ID,
        as_frame=True,
        parser="auto",
        data_home=str(data_home) if data_home is not None else None,
    )
    raw = bunch.frame.copy()

    # OpenML 1597 preserves original chronological order (48h = 172,792s)
    # and omits the raw Time column to prevent time-index feature leakage.
    if "Time" in raw.columns:
        time_sec = pd.to_numeric(raw["Time"], errors="coerce").to_numpy(dtype=float)
    else:
        time_sec = np.linspace(0.0, 172_792.0, len(raw))

    start_ts = pd.Timestamp("2013-09-01 00:00:00")
    timestamps = start_ts + pd.to_timedelta(time_sec, unit="s")

    # 1-hour operational windows (0..47) so the 20% test split spans ~10 consecutive hours
    window_index = (time_sec // 3600).astype(int)

    y_raw = raw["Class"]
    if str(y_raw.dtype) == "category" or y_raw.dtype == object:
        y = y_raw.astype(str).str.strip("'\"").astype(int).to_numpy()
    else:
        y = y_raw.astype(int).to_numpy()

    out = pd.DataFrame(
        {
            ID_COLUMN: [f"ULB_{i:06d}" for i in range(len(raw))],
            TIME_COLUMN: timestamps,
            "day_index": window_index,
            "amount_try": pd.to_numeric(raw["Amount"], errors="coerce").to_numpy(dtype=float),
        }
    )

    for col in ULB_FEATURE_COLUMNS:
        out[col] = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)

    out[TARGET_COLUMN] = y
    out = out.sort_values(TIME_COLUMN, kind="mergesort").reset_index(drop=True)
    return out
