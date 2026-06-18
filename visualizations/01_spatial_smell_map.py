"""Spatial smell map: hexbin of (robot_x, robot_y) colored by PC1 of the
feature-channel signal, with a companion visit-density panel.

Usage:
    python visualizations/01_spatial_smell_map.py
    python visualizations/01_spatial_smell_map.py --channel ch11_avg
    python visualizations/01_spatial_smell_map.py --gridsize 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import OUTPUT_DIR, fit_pca, get_feature_columns, humidity_residual, load_sensor_df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel", default=None, help="Single feature column name (e.g. ch11_avg). Default: PC1 of all feature channels.")
    p.add_argument("--gridsize", type=int, default=60, help="Hexbin grid resolution.")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out", default=str(OUTPUT_DIR / "spatial_map.png"))
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    df = df.dropna(subset=["robot_x_position", "robot_y_position"]).reset_index(drop=True)
    print(f"  {len(df):,} rows with positions.")

    if args.channel is not None:
        residual = humidity_residual(df)
        feature_cols = get_feature_columns(df)
        if args.channel in feature_cols:
            ch_idx = feature_cols.index(args.channel)
        else:
            # Fallback: try legacy value_N format
            ch_idx = int(args.channel.split("_")[1])
        signal = residual[:, ch_idx]
        label = f"humidity-decorrelated {args.channel}"
    else:
        residual = humidity_residual(df)
        _, scores = fit_pca(df, n=1, scaled=residual)
        signal = scores[:, 0]
        n_feat = len(get_feature_columns(df))
        label = f"PC1 of humidity-decorrelated {n_feat} feature channels"

    x = df["robot_x_position"].to_numpy()
    y = df["robot_y_position"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    hb = axes[0].hexbin(
        x, y, C=signal, gridsize=args.gridsize, reduce_C_function=np.mean,
        cmap="magma", linewidths=0.0,
    )
    axes[0].set_aspect("equal")
    axes[0].set_title(f"Mean {label} per cell")
    axes[0].set_xlabel("robot_x_position")
    axes[0].set_ylabel("robot_y_position")
    fig.colorbar(hb, ax=axes[0], label=label)

    hd = axes[1].hexbin(x, y, gridsize=args.gridsize, cmap="viridis", bins="log", linewidths=0.0)
    axes[1].set_aspect("equal")
    axes[1].set_title("Visit density (log scale)")
    axes[1].set_xlabel("robot_x_position")
    axes[1].set_ylabel("robot_y_position")
    fig.colorbar(hd, ax=axes[1], label="log10(samples per cell)")

    fig.suptitle(f"Office smell map  -  {df['timestamp'].min().date()} to {df['timestamp'].max().date()}", y=1.02)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
