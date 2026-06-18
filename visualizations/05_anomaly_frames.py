"""Anomaly detection on rolling-detrended, robust z-scored feature-channel smell vectors.

The previous formulation (global humidity-residual + IsolationForest) was
dominated by long-term sensor drift: the top-50 ended up being whichever
day had a baseline farthest from the dataset average, not actual events.

Pipeline:
  1. log1p the feature channels.
  2. Drop near-constant channels (MAD == 0) — they blow up after z-scoring.
  3. Subtract a centered rolling median per channel so each frame is compared
     against its temporal neighborhood (default window = 2 hours of frames).
     This removes drift across days/weeks without removing within-window events.
  4. Robust z-score with a sane MAD floor.
  5. IsolationForest, scoring the top-N globally.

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

from utils import OUTPUT_DIR, load_sensor_df, load_thumbnail, log_scale


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--contamination", type=float, default=0.005)
    p.add_argument("--mad-floor", type=float, default=0.1,
                   help="Lower bound for per-channel MAD to avoid blowup on near-constant channels.")
    p.add_argument("--rolling-window", type=str, default="2h",
                   help="Pandas time offset for rolling-median baseline window (e.g. 2h, 1D).")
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

    print("Building features...")
    X_full = log_scale(df)

    raw_mad = np.median(np.abs(X_full - np.median(X_full, axis=0)), axis=0) * 1.4826
    keep = raw_mad > 1e-6
    dropped = (~keep).sum()
    if dropped:
        print(f"  dropped {dropped} near-constant channels (MAD == 0): {np.where(~keep)[0].tolist()}")
    X = X_full[:, keep]

    win = args.rolling_window
    ts_index = pd.DatetimeIndex(df["timestamp"])
    df_X = pd.DataFrame(X, index=ts_index)
    roll_med = df_X.rolling(window=win, center=True, min_periods=20).median().to_numpy()
    X_d = X - roll_med
    valid_baseline = ~np.isnan(X_d).any(axis=1)
    print(f"  rolling-median detrended (window={win}); rows with valid baseline: {valid_baseline.sum():,}/{len(df):,}")

    med = np.nanmedian(X_d, axis=0)
    mad = np.nanmedian(np.abs(X_d - med), axis=0) * 1.4826
    mad = np.maximum(mad, args.mad_floor)
    Z = (X_d - med) / mad
    raw_norm = np.linalg.norm(X_full, axis=1)
    z_norm = np.linalg.norm(np.nan_to_num(Z, nan=0.0), axis=1)
    print(f"  Z range: [{np.nanmin(Z):.2f}, {np.nanmax(Z):.2f}], z_norm p99: {np.percentile(z_norm[valid_baseline], 99):.2f}")

    print(f"Fitting IsolationForest (contamination={args.contamination})...")
    model = IsolationForest(
        contamination=args.contamination,
        n_estimators=200, random_state=0, n_jobs=-1,
    )
    Z_fit = Z[valid_baseline]
    model.fit(Z_fit)
    scores = np.full(len(df), np.nan)
    scores[valid_baseline] = -model.score_samples(Z_fit)

    df = df.assign(
        anomaly_score=scores,
        raw_channel_norm=raw_norm,
        z_channel_norm=z_norm,
    )
    top = df.nlargest(args.top, "anomaly_score").reset_index(drop=True)

    keep_cols = [
        "timestamp", "anomaly_score", "frame_filename",
        "robot_x_position", "robot_y_position", "temperature", "humidity",
        "raw_channel_norm", "z_channel_norm",
    ]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    top[keep_cols].to_csv(args.out_csv, index=False)
    print(f"Saved {args.out_csv}")
    print(f"  top-{args.top}: {top['timestamp'].dt.date.nunique()} unique dates, "
          f"humidity [{top['humidity'].min():.1f}, {top['humidity'].max():.1f}], "
          f"hours {sorted(top['timestamp'].dt.hour.unique().tolist())}")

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
