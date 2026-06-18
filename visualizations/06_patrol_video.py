"""Patrol video: live frame + 64-channel bar chart + dot on the floorplan.

For each row in the chosen time range, composes a video frame with three panels:
    - Left: the robot's camera frame.
    - Top right: 64-channel bars (current value minus rolling baseline).
    - Bottom right: floorplan with full path faint and a moving dot.

Usage:
    python visualizations/06_patrol_video.py --start 2025-06-02T14:00 --end 2025-06-02T14:10
    python visualizations/06_patrol_video.py --start 2025-06-02T14:00 --end 2025-06-02T14:30 --fps 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import OUTPUT_DIR, frame_path, get_feature_columns, load_sensor_df, log_scale


def composite_frame(
    img_rgb: np.ndarray,
    bars: np.ndarray,
    bars_lim: tuple[float, float],
    path_xy: np.ndarray,
    cur_xy: tuple[float, float],
    floor_lim: tuple[tuple[float, float], tuple[float, float]],
    timestamp: str,
) -> np.ndarray:
    fig = plt.figure(figsize=(12, 6.75), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0], height_ratios=[1, 1])

    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(img_rgb)
    ax_img.set_axis_off()
    ax_img.set_title(timestamp, fontsize=10)

    n_channels = len(bars)
    ax_bar = fig.add_subplot(gs[0, 1])
    colors = ["#d94f4f" if v >= 0 else "#4f8fd9" for v in bars]
    ax_bar.bar(range(n_channels), bars, color=colors, width=0.95)
    ax_bar.set_ylim(*bars_lim)
    ax_bar.set_xlim(-0.5, n_channels - 0.5)
    ax_bar.set_title(f"{n_channels} feature channels (log delta vs 5-min baseline)", fontsize=9)
    ax_bar.set_xticks([0, n_channels // 4, n_channels // 2, 3 * n_channels // 4, n_channels - 1])
    ax_bar.tick_params(labelsize=7)
    ax_bar.axhline(0, color="black", lw=0.5)

    ax_map = fig.add_subplot(gs[1, 1])
    if len(path_xy) > 1:
        ax_map.plot(path_xy[:, 0], path_xy[:, 1], color="#888", lw=0.7, alpha=0.6)
    ax_map.scatter([cur_xy[0]], [cur_xy[1]], c="red", s=60, zorder=5)
    (xlim, ylim) = floor_lim
    ax_map.set_xlim(*xlim)
    ax_map.set_ylim(*ylim)
    ax_map.set_aspect("equal")
    ax_map.set_title("Robot position", fontsize=9)
    ax_map.tick_params(labelsize=7)

    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
    plt.close(fig)
    return buf


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", required=True, help="ISO timestamp, e.g. 2025-06-02T14:00")
    p.add_argument("--end", required=True, help="ISO timestamp, e.g. 2025-06-02T14:10")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--baseline-min", type=float, default=5.0, help="Rolling baseline window (minutes).")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    df = df.dropna(subset=["robot_x_position", "robot_y_position", "frame_filename"]).reset_index(drop=True)
    if df.empty:
        print("No rows in that range.")
        return
    print(f"  {len(df):,} rows.")

    print("Computing rolling baseline...")
    X = log_scale(df)
    feature_cols = get_feature_columns(df)
    df_indexed = df.set_index("timestamp")
    base_df = (
        pd.DataFrame(X, index=df_indexed.index, columns=feature_cols)
        .rolling(f"{int(args.baseline_min * 60)}s", min_periods=5)
        .median()
    )
    delta = X - base_df.to_numpy()

    floorplan_df = load_sensor_df()
    floorplan_df = floorplan_df.dropna(subset=["robot_x_position", "robot_y_position"])
    xlim = (floorplan_df["robot_x_position"].quantile(0.001), floorplan_df["robot_x_position"].quantile(0.999))
    ylim = (floorplan_df["robot_y_position"].quantile(0.001), floorplan_df["robot_y_position"].quantile(0.999))

    bars_lim = (
        float(np.nanpercentile(delta, 1)),
        float(np.nanpercentile(delta, 99)),
    )

    if args.out:
        out_path = Path(args.out)
    else:
        tag = f"{df['timestamp'].iloc[0].strftime('%Y%m%d_%H%M')}"
        out_path = OUTPUT_DIR / f"patrol_{tag}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Writing {out_path}...")
    writer = imageio.get_writer(out_path, fps=args.fps, codec="libx264", quality=7)
    path_xy_full = df[["robot_x_position", "robot_y_position"]].to_numpy()

    skipped = 0
    written = 0
    for i, row in df.iterrows():
        fp = frame_path(row["frame_filename"])
        if not fp.exists():
            skipped += 1
            continue
        try:
            img = imageio.imread(fp)
        except Exception:
            skipped += 1
            continue
        bars = np.nan_to_num(delta[i])
        composite = composite_frame(
            img_rgb=img,
            bars=bars,
            bars_lim=bars_lim,
            path_xy=path_xy_full[: i + 1],
            cur_xy=(row["robot_x_position"], row["robot_y_position"]),
            floor_lim=(xlim, ylim),
            timestamp=str(row["timestamp"]),
        )
        writer.append_data(composite)
        written += 1
        if written % 50 == 0:
            print(f"  {written}/{len(df)} frames")

    writer.close()
    print(f"Wrote {out_path}  ({written} frames, {skipped} skipped).")


if __name__ == "__main__":
    main()
