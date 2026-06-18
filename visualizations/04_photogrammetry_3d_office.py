"""Photogrammetric 3D reconstruction of the office, then drape smell on it.

Pipeline:
    1. Subsample frames spatially (one per ~0.25 m XY-bin) so COLMAP finishes.
    2. Symlink/copy the subsampled frames into output/colmap/images/.
    3. Run COLMAP feature_extractor -> exhaustive_matcher -> mapper.
    4. Read the sparse model's image positions, color each by PC1, write a
       PLY of camera positions to output/smell_pointcloud.ply.

Requires the `colmap` CLI on PATH. https://colmap.github.io/install.html
If COLMAP is missing, the script prints install hints and exits cleanly.

Usage:
    python visualizations/04_photogrammetry_3d_office.py
    python visualizations/04_photogrammetry_3d_office.py --max-frames 1500 --bin 0.3
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from utils import OUTPUT_DIR, fit_pca, frame_path, humidity_residual, load_sensor_df


def check_colmap() -> str | None:
    exe = shutil.which("colmap")
    if exe is None:
        print("ERROR: COLMAP not found on PATH.")
        print("Install: https://colmap.github.io/install.html")
        print("Windows: download a release zip and add COLMAP-x.x-windows-cuda\\COLMAP.bat to PATH.")
        return None
    return exe


def subsample_frames(df, bin_size: float, max_frames: int) -> list[int]:
    """Return df row indices, one per XY-bin, capped at max_frames."""
    df = df.dropna(subset=["robot_x_position", "robot_y_position", "frame_filename"])
    bx = (df["robot_x_position"] / bin_size).round().astype(int)
    by = (df["robot_y_position"] / bin_size).round().astype(int)
    seen = {}
    for i, (xb, yb) in zip(df.index, zip(bx, by)):
        seen.setdefault((xb, yb), i)
    idx = sorted(seen.values())
    if len(idx) > max_frames:
        step = len(idx) / max_frames
        idx = [idx[int(k * step)] for k in range(max_frames)]
    return idx


def read_colmap_images_bin(path: Path) -> dict[str, np.ndarray]:
    """Parse COLMAP sparse/0/images.bin and return {image_name: camera_center_xyz}."""
    centers: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        n_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_images):
            _img_id = struct.unpack("<I", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<dddd", f.read(32))
            tx, ty, tz = struct.unpack("<ddd", f.read(24))
            _camera_id = struct.unpack("<I", f.read(4))[0]
            name_bytes = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_bytes += c
            name = name_bytes.decode("utf-8", errors="replace")
            n_pts = struct.unpack("<Q", f.read(8))[0]
            f.read(n_pts * 24)  # skip 2D point observations

            R = quat_to_rot(qw, qx, qy, qz)
            t = np.array([tx, ty, tz])
            center = -R.T @ t
            centers[name] = center
    return centers


def quat_to_rot(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ])


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    assert xyz.shape == rgb.shape
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=float, default=0.25, help="XY bin size (meters) for spatial subsampling.")
    p.add_argument("--max-frames", type=int, default=2000)
    p.add_argument("--workdir", default=str(OUTPUT_DIR / "colmap"))
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    args = p.parse_args()

    colmap = check_colmap()
    if colmap is None:
        sys.exit(1)

    work = Path(args.workdir)
    images_dir = work / "images"
    sparse_dir = work / "sparse"
    db_path = work / "database.db"
    work.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print("Loading sensor data...")
    df = load_sensor_df(start=args.start, end=args.end)
    df = df.dropna(subset=["robot_x_position", "robot_y_position", "frame_filename"]).reset_index(drop=True)

    print(f"Subsampling frames at {args.bin} m bins (cap {args.max_frames})...")
    keep_idx = subsample_frames(df, args.bin, args.max_frames)
    sub = df.loc[keep_idx].reset_index(drop=True)
    print(f"  {len(sub):,} frames selected.")

    print("Staging frames into colmap/images...")
    for fn in sub["frame_filename"]:
        src = frame_path(fn)
        dst = images_dir / fn
        if dst.exists():
            continue
        if not src.exists():
            continue
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)

    if db_path.exists():
        db_path.unlink()

    print("Running COLMAP feature_extractor...")
    subprocess.run([
        colmap, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.single_camera", "1",
    ], check=True)

    print("Running COLMAP exhaustive_matcher...")
    subprocess.run([
        colmap, "exhaustive_matcher",
        "--database_path", str(db_path),
    ], check=True)

    print("Running COLMAP mapper (this is the slow step)...")
    subprocess.run([
        colmap, "mapper",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--output_path", str(sparse_dir),
    ], check=True)

    model_dir = next((d for d in sparse_dir.iterdir() if d.is_dir()), None)
    if model_dir is None:
        print("COLMAP produced no sparse model; aborting PLY export.")
        sys.exit(2)
    print(f"Sparse model: {model_dir}")

    print("Coloring cameras by smell PC1...")
    residual = humidity_residual(sub)
    _, scores = fit_pca(sub, n=1, scaled=residual)
    pc1 = scores[:, 0]
    name_to_pc1 = dict(zip(sub["frame_filename"], pc1))

    centers = read_colmap_images_bin(model_dir / "images.bin")
    xyz = []
    rgb = []
    cmap_lo, cmap_hi = np.percentile(pc1, [2, 98])
    for name, c in centers.items():
        v = name_to_pc1.get(name)
        if v is None:
            continue
        t = np.clip((v - cmap_lo) / max(cmap_hi - cmap_lo, 1e-9), 0, 1)
        r = int(255 * t)
        g = int(255 * (1 - abs(2 * t - 1)))
        b = int(255 * (1 - t))
        xyz.append(c)
        rgb.append([r, g, b])

    if not xyz:
        print("No camera centers matched smell rows; PLY not written.")
        return

    out_ply = OUTPUT_DIR / "smell_pointcloud.ply"
    write_ply(out_ply, np.array(xyz), np.array(rgb))
    print(f"Wrote {out_ply}  ({len(xyz)} cameras).")
    print("Open in MeshLab or CloudCompare. Point cloud also viewable via the COLMAP GUI.")


if __name__ == "__main__":
    main()
