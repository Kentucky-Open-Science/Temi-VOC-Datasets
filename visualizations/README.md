# Temi VOC Visualizations

Standalone Python scripts that turn the synchronized smell + image + pose data into spatial maps, smell-space clusterings, anomaly galleries, and a 3D office reconstruction.

All scripts read [../processed/new-sensor.csv](../processed/new-sensor.csv) and image files under [../frames/](../frames/). Outputs land in [output/](output/). No existing files are modified.

## Install

```bash
pip install -r visualizations/requirements.txt
```

Script 04 (photogrammetry) additionally requires the COLMAP CLI on `PATH`. See https://colmap.github.io/install.html. The other six scripts run without it.

## Run (from repo root)

```bash
python visualizations/01_spatial_smell_map.py
python visualizations/02_spacetime_3d_trail.py
python visualizations/03_umap_clusters_gallery.py
python visualizations/05_anomaly_frames.py
python visualizations/06_patrol_video.py --start 2025-06-02T14:00 --end 2025-06-02T14:10
python visualizations/07_seasonality_humidity.py
python visualizations/04_photogrammetry_3d_office.py --max-frames 2000   # optional, requires COLMAP
```

Every script accepts `--help`.

## What each one produces

| Script | Output | What you get |
| --- | --- | --- |
| 01 spatial smell map | `output/spatial_map.png` | Hexbin of robot path colored by PC1 of the 64-channel signal, plus a visit-density companion panel. |
| 02 space-time 3D trail | `output/spacetime_trail.html` | Interactive plotly scene: x, y, time, color = smell PC1. |
| 03 UMAP clusters + gallery | `output/umap_clusters.png`, `output/cluster_<id>_gallery.png` | UMAP embedding with HDBSCAN clusters; per-cluster grid of the 9 frames closest to the cluster centroid. |
| 04 photogrammetry | `output/colmap/sparse/`, `output/smell_pointcloud.ply` | COLMAP sparse reconstruction; cameras colored by smell PC1. |
| 05 anomaly detector | `output/anomalies_top50.png`, `output/anomalies.csv` | Isolation Forest on humidity-decorrelated 64-D vector; the weirdest 50 moments with their frames. |
| 06 patrol video | `output/patrol_<range>.mp4` | Side-by-side video: frame + 64-channel bars + dot on the floorplan. |
| 07 seasonality + humidity | `output/hourly_polar.png`, `output/humidity_residual.png` | Hour-of-day polar plot of mean PC1 by weekday; raw vs humidity-decorrelated traces for the 6 most humidity-coupled channels. |

## Shared utilities

[utils/loader.py](utils/loader.py) — `load_sensor_df()`, paths, `CHANNELS`.
[utils/preprocessing.py](utils/preprocessing.py) — `log_scale()`, `fit_pca()`, `humidity_residual()`.
[utils/frames.py](utils/frames.py) — `frame_path()`, `load_thumbnail()`.
