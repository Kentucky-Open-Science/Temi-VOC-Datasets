"""Two related plots: time-of-day seasonality and humidity decorrelation.

Panel A (hourly_polar.png): polar plot of mean PC1 by hour of day, one trace
per weekday. Reveals whether the office smells different Monday morning vs
Friday evening.

Panel B (humidity_residual.png): for the 6 channels most correlated with
humidity, side-by-side raw vs humidity-decorrelated time series. Shows how
much "smell" is actually HVAC noise.

Usage:
    python visualizations/07_seasonality_humidity.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import CHANNELS, OUTPUT_DIR, fit_pca, humidity_residual, load_sensor_df, log_scale


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def panel_a_polar(df, residual: np.ndarray, out_path: Path) -> None:
    _, scores = fit_pca(df, n=1, scaled=residual)
    pc1 = scores[:, 0]

    hour = df["timestamp"].dt.hour.to_numpy()
    weekday = df["timestamp"].dt.weekday.to_numpy()

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    palette = plt.cm.viridis(np.linspace(0, 1, 7))
    for d in range(7):
        means = []
        for h in range(24):
            mask = (weekday == d) & (hour == h)
            means.append(pc1[mask].mean() if mask.any() else np.nan)
        means = np.array(means)
        finite = ~np.isnan(means)
        if finite.sum() < 4:
            continue
        a = np.concatenate([angles[finite], angles[finite][:1]])
        m = np.concatenate([means[finite], means[finite][:1]])
        ax.plot(a, m, color=palette[d], lw=2, label=WEEKDAYS[d])

    ax.set_xticks(np.linspace(0, 2 * np.pi, 24, endpoint=False))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
    ax.set_title("Mean smell PC1 by hour of day, per weekday", pad=20)
    ax.legend(loc="lower right", bbox_to_anchor=(1.18, 0.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def panel_b_humidity(df, out_path: Path) -> None:
    X = log_scale(df)
    H = df["humidity"].to_numpy()
    corrs = np.array([np.corrcoef(X[:, i], H)[0, 1] for i in range(64)])
    top = np.argsort(np.abs(corrs))[::-1][:6]

    residual = humidity_residual(df)
    t = df["timestamp"].to_numpy()

    fig, axes = plt.subplots(6, 1, figsize=(13, 11), sharex=True)
    for ax, ch_idx in zip(axes, top):
        raw = X[:, ch_idx]
        res = residual[:, ch_idx]
        ax.plot(t, raw - raw.mean(), color="#888", lw=0.5, alpha=0.7, label=f"raw (corr w/ humidity = {corrs[ch_idx]:+.2f})")
        ax.plot(t, res - res.mean(), color="#d94f4f", lw=0.5, alpha=0.85, label="humidity-decorrelated")
        ax.set_ylabel(CHANNELS[ch_idx], fontsize=9)
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("time")
    fig.suptitle("Humidity decorrelation: raw vs residual on the 6 most humidity-coupled channels", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out-polar", default=str(OUTPUT_DIR / "hourly_polar.png"))
    p.add_argument("--out-humidity", default=str(OUTPUT_DIR / "humidity_residual.png"))
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    print(f"  {len(df):,} rows.")

    residual = humidity_residual(df)

    Path(args.out_polar).parent.mkdir(parents=True, exist_ok=True)
    panel_a_polar(df, residual, Path(args.out_polar))
    panel_b_humidity(df, Path(args.out_humidity))


if __name__ == "__main__":
    main()
