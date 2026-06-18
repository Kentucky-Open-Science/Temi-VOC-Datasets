"""UMAP embedding of the feature-channel signature, clustered with HDBSCAN.

For each cluster, finds the 9 rows nearest its centroid (in feature residual
space), loads their frames, and saves a 3x3 thumbnail grid. This is the
"what does each smell look like?" deliverable.

Usage:
    python visualizations/03_umap_clusters_gallery.py
    python visualizations/03_umap_clusters_gallery.py --sample 12000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import umap
from PIL import Image, ImageDraw

from utils import OUTPUT_DIR, humidity_residual, load_sensor_df, load_thumbnail


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=int, default=8000, help="Rows to embed (UMAP scales poorly past ~30k).")
    p.add_argument("--min-cluster-size", type=int, default=80)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out-scatter", default=str(OUTPUT_DIR / "umap" / "umap_clusters.png"))
    p.add_argument("--out-prefix", default=str(OUTPUT_DIR / "umap" / "cluster"))
    args = p.parse_args()

    print(f"Loading {args.sample:,} sampled rows...")
    df = load_sensor_df(start=args.start, end=args.end, sample_n=args.sample)
    print(f"  {len(df):,} rows.")

    print("Computing humidity-residual...")
    X = humidity_residual(df)

    print("Fitting UMAP...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.05)
    embedding = reducer.fit_transform(X)

    print("Clustering with HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=10)
    labels = clusterer.fit_predict(embedding)
    n_clusters = labels.max() + 1
    n_noise = (labels == -1).sum()
    print(f"  found {n_clusters} clusters; {n_noise} noise points.")

    fig, ax = plt.subplots(figsize=(10, 8))
    palette = plt.cm.tab20(np.linspace(0, 1, max(n_clusters, 1)))
    ax.scatter(
        embedding[labels == -1, 0],
        embedding[labels == -1, 1],
        c="lightgray", s=4, alpha=0.4, label="noise",
    )
    for k in range(n_clusters):
        mask = labels == k
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=[palette[k]], s=8, alpha=0.7, label=f"cluster {k} (n={mask.sum()})",
        )
    ax.set_title("UMAP of feature-channel humidity-residual smell signatures")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", fontsize=8, markerscale=1.5)
    fig.tight_layout()
    Path(args.out_scatter).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_scatter, dpi=150)
    plt.close(fig)
    print(f"Saved {args.out_scatter}")

    print("Building per-cluster frame galleries...")
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    for k in range(n_clusters):
        mask = labels == k
        if mask.sum() == 0:
            continue
        cluster_X = X[mask]
        centroid = cluster_X.mean(axis=0)
        dists = np.linalg.norm(cluster_X - centroid, axis=1)
        order = np.argsort(dists)[:9]
        sub_df = df[mask].reset_index(drop=True).iloc[order]

        thumbs = []
        for _, row in sub_df.iterrows():
            img = load_thumbnail(row["frame_filename"], size=256)
            if img is None:
                img = Image.new("RGB", (256, 256), (40, 40, 40))
            else:
                canvas = Image.new("RGB", (256, 256), (40, 40, 40))
                ox = (256 - img.width) // 2
                oy = (256 - img.height) // 2
                canvas.paste(img, (ox, oy))
                img = canvas
            draw = ImageDraw.Draw(img)
            stamp = str(row["timestamp"])[:19]
            draw.rectangle([(0, 240), (256, 256)], fill=(0, 0, 0))
            draw.text((4, 242), stamp, fill=(255, 255, 255))
            thumbs.append(img)

        grid = Image.new("RGB", (256 * 3, 256 * 3 + 30), (20, 20, 20))
        for i, t in enumerate(thumbs):
            r, c = divmod(i, 3)
            grid.paste(t, (c * 256, r * 256 + 30))
        d = ImageDraw.Draw(grid)
        d.text((6, 6), f"Cluster {k}  -  n={mask.sum()}  -  9 closest to centroid", fill=(255, 255, 255))

        out = f"{args.out_prefix}_{k:02d}_gallery.png"
        grid.save(out)
        print(f"  cluster {k}: saved {out}")


if __name__ == "__main__":
    main()
