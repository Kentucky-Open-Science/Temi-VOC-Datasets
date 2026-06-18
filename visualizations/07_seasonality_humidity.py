"""Two related plots: time-of-day seasonality and humidity decorrelation.

Panel A (hourly_heatmap.png): heatmap of mean PC1 by weekday and hour of day
(8am-4pm). Reveals whether the office smells different Monday morning vs
Friday afternoon.

Panel B (humidity_residual.png): for the 6 channels most correlated with
humidity, side-by-side raw vs humidity-decorrelated time series. Shows how
much "smell" is actually HVAC noise.

Usage:
    python visualizations/07_seasonality_humidity.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from utils import OUTPUT_DIR, fit_pca, get_feature_columns, humidity_residual, load_sensor_df, log_scale


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
HOURS = list(range(8, 17))


def panel_a_heatmap(df, residual: np.ndarray, out_path: Path) -> None:
    _, scores = fit_pca(df, n=1, scaled=residual)
    pc1 = scores[:, 0]

    hour = df["timestamp"].dt.hour.to_numpy()
    weekday = df["timestamp"].dt.weekday.to_numpy()

    grid = np.full((len(WEEKDAYS), len(HOURS)), np.nan)
    for d in range(len(WEEKDAYS)):
        for j, h in enumerate(HOURS):
            mask = (weekday == d) & (hour == h)
            if mask.any():
                grid[d, j] = pc1[mask].mean()

    vmax = np.nanmax(np.abs(grid))
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(HOURS)))
    ax.set_xticklabels([f"{h:02d}" for h in HOURS])
    ax.set_yticks(range(len(WEEKDAYS)))
    ax.set_yticklabels(WEEKDAYS)
    ax.set_xlabel("hour of day")
    ax.set_title("Mean smell PC1 by weekday and hour (8am-5pm)")
    fig.colorbar(im, ax=ax, label="mean PC1")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def panel_b_humidity(df, out_path: Path) -> None:
    X = log_scale(df)
    feature_cols = get_feature_columns(df)
    n_feat = X.shape[1]
    H = df["humidity"].to_numpy()
    corrs = np.array([np.corrcoef(X[:, i], H)[0, 1] for i in range(n_feat)])
    top = np.argsort(np.abs(corrs))[::-1][:4]

    residual = humidity_residual(df)
    res_corrs = np.array([np.corrcoef(residual[:, i], H)[0, 1] for i in top])
    t = df["timestamp"].to_numpy()

    raw_color = "#1f77b4"
    res_color = "#d95f0e"
    hum_color = "#555555"

    fig = plt.figure(figsize=(13, 9), constrained_layout=True)
    gs = fig.add_gridspec(5, 2, height_ratios=[0.6, 1, 1, 1, 1])

    ax_h = fig.add_subplot(gs[0, :])
    ax_h.plot(t, H, color=hum_color, lw=0.7)
    ax_h.set_ylabel("humidity (%)", fontsize=11)
    ax_h.grid(alpha=0.2)
    ax_h.tick_params(labelsize=10, labelbottom=False)

    bottom_axes = []
    for i, ch_idx in enumerate(top):
        ax_l = fig.add_subplot(gs[i + 1, 0], sharex=ax_h)
        ax_r = fig.add_subplot(gs[i + 1, 1], sharex=ax_h)

        raw = X[:, ch_idx] - X[:, ch_idx].mean()
        res = residual[:, ch_idx] - residual[:, ch_idx].mean()

        ax_l.plot(t, raw, color=raw_color, lw=0.6)
        ax_r.plot(t, res, color=res_color, lw=0.6)

        ymax = float(max(np.abs(raw).max(), np.abs(res).max())) * 1.05
        ax_l.set_ylim(-ymax, ymax)
        ax_r.set_ylim(-ymax, ymax)

        ax_l.set_ylabel(feature_cols[ch_idx], fontsize=11)

        annot_style = dict(
            fontsize=10, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85),
        )
        ax_l.text(0.02, 0.93, f"r = {corrs[ch_idx]:+.2f}", transform=ax_l.transAxes, **annot_style)
        ax_r.text(0.02, 0.93, f"r = {res_corrs[i]:+.2f}", transform=ax_r.transAxes, **annot_style)

        for ax in (ax_l, ax_r):
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=10)
            if i < len(top) - 1:
                ax.tick_params(labelbottom=False)

        if i == 0:
            ax_l.set_title("Raw (log, centered)", fontsize=12)
            ax_r.set_title("After humidity decorrelation", fontsize=12)

        if i == len(top) - 1:
            bottom_axes.extend([ax_l, ax_r])

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    for ax in bottom_axes:
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

    fig.suptitle(
        "Humidity decorrelation removes the HVAC envelope from the four most humidity-coupled channels",
        fontsize=14,
    )

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out-heatmap", default=str(OUTPUT_DIR / "hourly_heatmap.png"))
    p.add_argument("--out-humidity", default=str(OUTPUT_DIR / "humidity_residual.png"))
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    print(f"  {len(df):,} rows.")

    residual = humidity_residual(df)

    Path(args.out_heatmap).parent.mkdir(parents=True, exist_ok=True)
    panel_a_heatmap(df, residual, Path(args.out_heatmap))
    panel_b_humidity(df, Path(args.out_humidity))


if __name__ == "__main__":
    main()
