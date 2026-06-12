"""Transform raw 64-channel sensor data into meaningful feature columns
using the Configuration A channel mapping.

Channel map legend:
  - 999: inactive/base reference channels → dropped
  - 1–15: active feature IDs, each repeated 3× (one per detector type)
  - 16: temperature → kept as-is
  - 17: humidity → kept as-is

Usage:
    python 2_prepare_features.py              # keep all 45 individual channels
    python 2_prepare_features.py --average    # average replicates → 15 feature columns
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Configuration A channel mapping (66 elements: 64 value_* + temperature + humidity)
CHANNEL_MAP = [
    999, 999, 11, 11, 11,  3,  3,  3,  2,  2,  2,  1,  1,  1, 999, 999,
    999, 999, 999, 999, 999,  9,  9,  9,  6,  6,  6,  5,  5,  5, 999, 999,
    999, 999, 14, 14, 14, 10, 10, 10,  7,  7,  7,  4,  4,  4, 999, 999,
    999, 999, 15, 15, 15, 13, 13, 13, 12, 12, 12,  8,  8,  8, 999, 999,
    16, 17,
]

INPUT_DIR = Path("processed")
OUTPUT_DIR = Path("processed")
INPUT_FILES = ["new-sensor.csv", "old-sensor.csv"]

# Columns that are NOT value_* channels and should pass through unchanged
PASSTHROUGH_COLS = [
    "timestamp",
    "temperature",
    "humidity",
    "robot_x_position",
    "robot_y_position",
    "frame_filename",
]


def get_value_columns(df: pd.DataFrame) -> list[str]:
    """Return sorted list of 'value_*' columns present in the dataframe."""
    return sorted(
        [c for c in df.columns if c.startswith("value_")],
        key=lambda x: int(x.split("_")[1]),
    )


def process_dataframe(df: pd.DataFrame, average: bool) -> pd.DataFrame:
    """Apply channel mapping to a dataframe.

    Args:
        df: DataFrame with value_0..value_63 columns plus metadata.
        average: If True, average the 3 replicate channels per feature ID.

    Returns:
        DataFrame with feature columns (ch{id}_avg or ch{id}_{replica}),
        temperature, humidity, and any passthrough metadata columns.
    """
    value_cols = get_value_columns(df)

    if len(value_cols) != 64:
        print(f"  Warning: expected 64 value_* columns, found {len(value_cols)}.")

    # Separate passthrough columns (those that exist in this dataframe)
    passthrough = [c for c in PASSTHROUGH_COLS if c in df.columns]
    meta_df = df[passthrough].copy() if passthrough else pd.DataFrame(index=df.index)

    # Build mapping: feature_id → list of (column_name, column_index)
    # Only for feature IDs 1–15 (not 999, 16, 17)
    feature_groups: dict[int, list[str]] = {}
    for i, col in enumerate(value_cols):
        if i >= len(CHANNEL_MAP):
            break
        fid = CHANNEL_MAP[i]
        if fid not in (999, 16, 17):
            feature_groups.setdefault(fid, []).append(col)

    # Build output columns
    result_parts = []
    col_names = []

    for fid in sorted(feature_groups.keys()):
        cols = feature_groups[fid]
        if average:
            avg_series = df[cols].mean(axis=1)
            result_parts.append(avg_series)
            col_names.append(f"ch{fid}_avg")
        else:
            for r, col in enumerate(cols):
                result_parts.append(df[col])
                col_names.append(f"ch{fid}_{r}")

    # Add temperature and humidity from the value_* columns (indices 64, 65)
    # These were already renamed by 0_process_raw.py, but we also handle the
    # case where they might still be value_64/value_65
    if "temperature" in df.columns:
        result_parts.append(df["temperature"])
        col_names.append("temperature")
    elif len(value_cols) > 64:
        result_parts.append(df[value_cols[64]])
        col_names.append("temperature")

    if "humidity" in df.columns:
        result_parts.append(df["humidity"])
        col_names.append("humidity")
    elif len(value_cols) > 65:
        result_parts.append(df[value_cols[65]])
        col_names.append("humidity")

    # Build result dataframe
    result = pd.concat(result_parts, axis=1)
    result.columns = col_names

    # Prepend passthrough columns (timestamp first, then metadata)
    for col in passthrough:
        if col not in ("temperature", "humidity"):
            result.insert(0, col, meta_df[col])

    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--average",
        action="store_true",
        help="Average the 3 replicate channels per feature ID into a single column.",
    )
    args = p.parse_args()

    for filename in INPUT_FILES:
        input_path = INPUT_DIR / filename
        if not input_path.exists():
            print(f"Skipping {input_path} (not found).")
            continue

        print(f"Processing {input_path}...")
        df = pd.read_csv(input_path, low_memory=False)
        print(f"  Input shape: {df.shape}")

        result = process_dataframe(df, average=args.average)

        stem = Path(filename).stem
        suffix = "-features"
        output_name = f"{stem}{suffix}.csv"
        output_path = OUTPUT_DIR / output_name
        result.to_csv(output_path, index=False)

        n_features = len([c for c in result.columns if c.startswith("ch")])
        print(f"  Output shape: {result.shape}  ({n_features} feature columns)")
        print(f"  Saved {output_path}")
        print()

    print("Done.")


if __name__ == "__main__":
    main()
