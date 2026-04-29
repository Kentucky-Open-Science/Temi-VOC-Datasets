"""Anomaly detection on humidity-decorrelated 64-D smell vectors.

Fits IsolationForest, sorts rows by anomaly score, and renders the top-N
frames as a thumbnail grid annotated with timestamp and score.

Usage:
    python visualizations/05_anomaly_frames.py
    python visualizations/05_anomaly_frames.py --top 50 --contamination 0.005
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import IsolationForest

from utils import OUTPUT_DIR, humidity_residual, load_sensor_df, load_thumbnail


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--contamination", type=float, default=0.005)
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--thumb", type=int, default=200)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out-grid", default=str(OUTPUT_DIR / "anomalies_top50.png"))
    p.add_argument("--out-csv", default=str(OUTPUT_DIR / "anomalies.csv"))
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    df = df.dropna(subset=["frame_filename"]).reset_index(drop=True)
    print(f"  {len(df):,} rows.")

    print("Computing humidity-residual...")
    X = humidity_residual(df)

    print(f"Fitting IsolationForest (contamination={args.contamination})...")
    model = IsolationForest(
        contamination=args.contamination, n_estimators=200, random_state=0, n_jobs=-1,
    )
    model.fit(X)
    scores = -model.score_samples(X)  # higher = weirder

    df = df.assign(anomaly_score=scores)
    top = df.nlargest(args.top, "anomaly_score").reset_index(drop=True)

    keep_cols = [
        "timestamp", "anomaly_score", "frame_filename",
        "robot_x_position", "robot_y_position", "temperature", "humidity",
    ]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    top[keep_cols].to_csv(args.out_csv, index=False)
    print(f"Saved {args.out_csv}")

    cols = args.cols
    rows = (len(top) + cols - 1) // cols
    cell = args.thumb
    label_h = 18
    grid = Image.new("RGB", (cols * cell, rows * (cell + label_h)), (12, 12, 12))
    draw = ImageDraw.Draw(grid)

    for i, row in top.iterrows():
        img = load_thumbnail(row["frame_filename"], size=cell)
        canvas = Image.new("RGB", (cell, cell), (40, 40, 40))
        if img is not None:
            ox = (cell - img.width) // 2
            oy = (cell - img.height) // 2
            canvas.paste(img, (ox, oy))
        r, c = divmod(i, cols)
        x0 = c * cell
        y0 = r * (cell + label_h)
        grid.paste(canvas, (x0, y0))
        label = f"{pd.Timestamp(row['timestamp']).strftime('%Y-%m-%d %H:%M')}  s={row['anomaly_score']:.2f}"
        draw.rectangle([(x0, y0 + cell), (x0 + cell, y0 + cell + label_h)], fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + cell + 3), label, fill=(255, 255, 255))

    grid.save(args.out_grid)
    print(f"Saved {args.out_grid}")


if __name__ == "__main__":
    main()
