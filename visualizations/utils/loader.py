from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SENSOR_CSV = REPO_ROOT / "processed" / "new-sensor-features.csv"
FRAMES_DIR = REPO_ROOT / "frames"
OUTPUT_DIR = REPO_ROOT / "visualizations" / "output"

# Legacy channel list (64 value_* columns) — kept for backward compatibility.
# New code should use get_feature_columns(df) to dynamically detect feature columns.
CHANNELS: list[str] = [f"value_{i}" for i in range(64)]

META_COLS = [
    "timestamp",
    "temperature",
    "humidity",
    "robot_x_position",
    "robot_y_position",
    "frame_filename",
]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of smell feature column names present in a dataframe.

    Detects columns matching the pattern from 2_prepare_features.py:
      - ch{id}_avg  (averaged format)
      - ch{id}_{replica}  (non-averaged format)

    Falls back to 'value_*' columns if no 'ch*' columns are found.
    """
    ch_cols = sorted(
        [c for c in df.columns if c.startswith("ch")],
        key=lambda x: (int(x[2:].split("_")[0]), x),
    )
    if ch_cols:
        return ch_cols
    # Fallback: use legacy value_* columns
    return sorted(
        [c for c in df.columns if c.startswith("value_")],
        key=lambda x: int(x.split("_")[1]),
    )


def load_sensor_df(
    start: Optional[str] = None,
    end: Optional[str] = None,
    sample_n: Optional[int] = None,
    seed: int = 0,
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    path = Path(csv_path) if csv_path is not None else SENSOR_CSV
    if not path.exists():
        raise FileNotFoundError(f"Sensor CSV not found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp"])

    if start is not None:
        df = df[df["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["timestamp"] <= pd.Timestamp(end)]

    df = df.sort_values("timestamp").reset_index(drop=True)

    if sample_n is not None and sample_n < len(df):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(df), size=sample_n, replace=False))
        df = df.iloc[idx].reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return df
