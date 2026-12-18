#!/usr/bin/env python3
"""Clustering improvement loop: try graph-clustering configs on the
cached PCA-50 space, score them, and render UMAP screenshots.

Usage:
  tune_cluster.py baseline            # render current points.jsonl labels
  tune_cluster.py NAME K RES          # Leiden on SNN(k=K), resolution=RES
  tune_cluster.py NAME K RES --umap path.npy   # display coords override

Outputs: output/tune_<name>.png, output/labels_<name>.npy, and one
metrics line on stdout.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def render(xy, labels, title, path, noise_label=-1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.asarray(labels)
    uniq = sorted(set(labels.tolist()) - {noise_label})
    cmap = plt.get_cmap("hsv")
    hues = np.linspace(0, 1, max(len(uniq), 1), endpoint=False)
    np.random.default_rng(7).shuffle(hues)  # keep neighbouring ids apart
    color = {c: cmap(hues[i]) for i, c in enumerate(uniq)}
    fig, ax = plt.subplots(figsize=(16, 12), dpi=100)
    noise = labels == noise_label
    if noise.any():
        ax.scatter(xy[noise, 0], xy[noise, 1], s=1, c="#cccccc",
                   alpha=0.35, linewidths=0, rasterized=True)
    rng = np.random.default_rng(0)
    for c in uniq:
        m = labels == c
        ax.scatter(xy[m, 0], xy[m, 1], s=2, color=color[c], alpha=0.75,
                   linewidths=0, rasterized=True)
    ax.set_title(f"{title}  (clusters={len(uniq)}, noise={int(noise.sum())})")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"rendered {path}")


def metrics(xy, labels, name):
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels[labels >= 0], return_counts=True)
    n = len(labels)
    small30 = int((counts < 30).sum())
    small50 = int((counts < 50).sum())
    pts_small = int(counts[counts < 50].sum())
    # visual fragmentation proxy: share of a point's 10 nearest neighbours
    # in the 2D UMAP layout that carry the same label (sampled)
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(0)
    sample = rng.choice(n, size=min(5000, n), replace=False)
    nn = NearestNeighbors(n_neighbors=11).fit(xy)
    idx = nn.kneighbors(xy[sample], return_distance=False)[:, 1:]
    same = (labels[idx] == labels[sample][:, None]).mean()
    print(f"[{name}] clusters={len(uniq)} noise={int((labels < 0).sum())} "
          f"small<30={small30} small<50={small50} "
          f"pts_in_small<50={pts_small} ({pts_small / n:.1%}) "
          f"median_size={int(np.median(counts))} "
          f"umap_label_consistency={same:.3f}", flush=True)


def snn_graph(x50, k):
    from scipy import sparse
    from sklearn.neighbors import NearestNeighbors

    n = x50.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    idx = nn.fit(x50).kneighbors(x50, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix(
        (np.ones(n * k, dtype=np.float32), (rows, idx.ravel())),
        shape=(n, n))
    S = (A @ A.T).tocoo()
    keep = S.row < S.col
    r, c, s = S.row[keep], S.col[keep], S.data[keep]
    w = s / (2 * k - s)
    m = w >= 1 / 15
    return r[m], c[m], w[m]


def leiden(x50, k, res):
    import igraph as ig
    import leidenalg

    r, c, w = snn_graph(x50, k)
    g = ig.Graph(n=x50.shape[0], edges=list(zip(r.tolist(), c.tolist())),
                 edge_attrs={"weight": w.tolist()})
    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=res, seed=42)
    labels = np.array(part.membership)
    print(f"modularity={g.modularity(labels, weights='weight'):.4f}",
          flush=True)
    return labels


def main():
    mode = sys.argv[1]
    if "--umap" in sys.argv:
        xy = np.load(sys.argv[sys.argv.index("--umap") + 1])
    else:
        xy = np.load(DATA / "umap_xy.npy")
    if mode == "baseline":
        labels = []
        for l in open(DATA / "points.jsonl", encoding="utf-8"):
            labels.append(json.loads(l)["cluster"])
        labels = np.array(labels)
        render(xy, labels, "baseline: HDBSCAN (PCA50, euclidean)",
               OUT / "tune_baseline.png")
        metrics(xy, labels, "baseline")
        return
    if mode == "show":
        name = sys.argv[2]
        labels = np.load(sys.argv[3])
        if "--umap" in sys.argv:
            xy = np.load(sys.argv[sys.argv.index("--umap") + 1])
        render(xy, labels, name, OUT / f"tune_{name}.png", noise_label=-999)
        metrics(xy, labels, name)
        return
    name, k, res = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    if "--umap" in sys.argv:
        xy = np.load(sys.argv[sys.argv.index("--umap") + 1])
    x50 = np.load(DATA / "pca50.npy")
    labels = leiden(x50, k, res)
    np.save(OUT / f"labels_{name}.npy", labels)
    render(xy, labels, f"Leiden k={k} res={res}", OUT / f"tune_{name}.png",
           noise_label=-999)
    metrics(xy, labels, name)


if __name__ == "__main__":
    main()
