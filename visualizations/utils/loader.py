from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SENSOR_CSV = REPO_ROOT / "processed" / "new-sensor.csv"
FRAMES_DIR = REPO_ROOT / "frames"
OUTPUT_DIR = REPO_ROOT / "visualizations" / "output"

CHANNELS: list[str] = [f"value_{i}" for i in range(64)]
META_COLS = [
    "timestamp",
    "temperature",
    "humidity",
    "robot_x_position",
    "robot_y_position",
    "frame_filename",
]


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
