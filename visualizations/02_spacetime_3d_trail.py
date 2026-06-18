"""Interactive 3D space-time smell trail.

Plotly Scatter3d with axes (robot_x, robot_y, days_since_start), colored by
PC1 of the 64-channel signal. Hover shows timestamp and frame_filename.

Usage:
    python visualizations/02_spacetime_3d_trail.py
    python visualizations/02_spacetime_3d_trail.py --sample 15000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from utils import OUTPUT_DIR, fit_pca, humidity_residual, load_sensor_df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=int, default=10000, help="Subsample size to keep HTML lean.")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out", default=str(OUTPUT_DIR / "spacetime_trail.html"))
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end, sample_n=args.sample)
    df = df.dropna(subset=["robot_x_position", "robot_y_position"]).reset_index(drop=True)
    print(f"  {len(df):,} rows.")

    residual = humidity_residual(df)
    _, scores = fit_pca(df, n=3, scaled=residual)

    t0 = df["timestamp"].min()
    days = (df["timestamp"] - t0).dt.total_seconds().to_numpy() / 86400.0

    hover = [
        f"{ts}<br>frame: {fn}<br>x={x:.2f} y={y:.2f}<br>PC1={pc1:.2f}"
        for ts, fn, x, y, pc1 in zip(
            df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            df["frame_filename"],
            df["robot_x_position"],
            df["robot_y_position"],
            scores[:, 0],
        )
    ]

    fig = go.Figure(
        data=go.Scatter3d(
            x=df["robot_x_position"],
            y=df["robot_y_position"],
            z=days,
            mode="markers",
            marker=dict(
                size=2.2,
                color=scores[:, 0],
                colorscale="Turbo",
                opacity=0.75,
                colorbar=dict(title="PC1"),
            ),
            text=hover,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=f"Space-time smell trail ({df['timestamp'].min().date()} to {df['timestamp'].max().date()})",
        scene=dict(
            xaxis_title="robot_x_position",
            yaxis_title="robot_y_position",
            zaxis_title=f"days since {t0.date()}",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
    print(f"Saved {out_path}  (size: {out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
