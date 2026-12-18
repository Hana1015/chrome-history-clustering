"""Cluster the subtitle-integrated corpus (embeddings_subs_centered.npy)
with the standard pipeline at a fixed resolution: PCA 20, kNN k=20,
SNN (Jaccard, prune <1/15), Leiden res 0.3, UMAP n_neighbors=30 for
display. Same as cluster_centered.py, plus the project silhouette
protocol (cosine, fixed 6,000-point sample, seed 42, in the centered
768-dim space). Writes data/leiden_labels_subs.npy,
data/points_subs.jsonl and output/subs_recluster_report.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
RES = 0.3
sys.path.insert(0, str(ROOT / "scripts"))
from feat_lib import silhouette6k  # noqa: E402


def main() -> None:
    import igraph as ig
    import leidenalg
    import umap
    from scipy import sparse
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    X = np.load(DATA / "embeddings_subs_centered.npy").astype(np.float32)
    urls = json.loads((DATA / "emb_urls_subs.json").read_text())
    n = len(urls)
    print(f"docs: {n}", flush=True)

    Xp = PCA(n_components=20, random_state=42).fit_transform(X)
    print(f"pca20: {Xp.shape}", flush=True)

    k = 20
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    idx = nn.fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (rows, idx.ravel())), shape=(n, n))
    S = (A @ A.T).tocoo()
    keep = S.row < S.col
    r, c, s = S.row[keep], S.col[keep], S.data[keep]
    w = s / (2 * k - s)
    m = w >= 1 / 15
    g = ig.Graph(n=n, edges=list(zip(r[m].tolist(), c[m].tolist())), edge_attrs={"weight": w[m].tolist()})
    print(f"snn edges: {int(m.sum())}", flush=True)

    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=RES, seed=42)
    labels = np.array(part.membership)
    cnt = len(set(labels.tolist()))
    modularity = float(part.modularity)
    print(f"res {RES}: {cnt} clusters, modularity {modularity:.4f}", flush=True)
    np.save(DATA / "leiden_labels_subs.npy", labels)

    sil = silhouette6k(X, labels)
    print(f"silhouette (6k sample, cosine, centered space): {sil:.4f}", flush=True)

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    xy = reducer.fit_transform(Xp)
    print("umap done", flush=True)

    nn2 = NearestNeighbors(n_neighbors=11, metric="euclidean")
    idx2 = nn2.fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    consistency = float((labels[idx2] == labels[:, None]).mean())
    print(f"umap consistency: {consistency:.3f}", flush=True)

    base_points = {}
    for l in open(DATA / "points_plus_base.jsonl", encoding="utf-8"):
        p = json.loads(l)
        base_points[p["url"]] = p
    plus_titles = {}
    tp = DATA / "texts_plus.jsonl"
    if tp.exists():
        for l in open(tp, encoding="utf-8"):
            r = json.loads(l)
            if r.get("page_title"):
                plus_titles[r["url"]] = r["page_title"]
    with open(DATA / "points_subs.jsonl", "w", encoding="utf-8") as f:
        for i, u in enumerate(urls):
            q = dict(base_points[u])
            if u in plus_titles:
                q["title"] = plus_titles[u]
            q["x"] = float(xy[i, 0])
            q["y"] = float(xy[i, 1])
            q["cluster"] = int(labels[i])
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sizes = {str(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
    report = {
        "docs": n,
        "pca_components": 20,
        "resolution": RES,
        "clusters": cnt,
        "modularity": round(modularity, 4),
        "silhouette_6k_cosine": round(sil, 4),
        "umap_label_consistency": round(consistency, 3),
        "sizes": sizes,
    }
    (OUT / "subs_recluster_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote points_subs.jsonl + subs_recluster_report.json", flush=True)


if __name__ == "__main__":
    main()
