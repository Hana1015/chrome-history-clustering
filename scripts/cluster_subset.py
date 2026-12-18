"""Re-cluster only the points in v3 clusters {0,5,6,8,9,10}
(16,248 docs) with the same pipeline as cluster_v2.py: PCA 20,
kNN k=20, SNN (Jaccard, prune <1/15), Leiden resolution scan
targeting ~30 clusters, UMAP for display.

Writes data/leiden_labels_subset.npy, data/subset_rows.json,
data/points_subset.jsonl and output/subset_report.json (including,
per new cluster, the breakdown of original v3 clusters).
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
SOURCE_CLUSTERS = [0, 5, 6, 8, 9, 10]
TARGET = 30
RES_SCAN = [0.30, 0.40, 0.50, 0.60]


def main() -> None:
    import igraph as ig
    import leidenalg
    import umap
    from scipy import sparse
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    X = np.load(DATA / "embeddings_v2.npy").astype(np.float32)
    orig = np.load(DATA / "leiden_labels_v2.npy")
    rows = np.where(np.isin(orig, SOURCE_CLUSTERS))[0]
    Xs = X[rows]
    n = len(rows)
    print(f"subset docs: {n}", flush=True)

    Xp = PCA(n_components=20, random_state=42).fit_transform(Xs)
    print(f"pca20: {Xp.shape}", flush=True)

    k = 20
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    idx = nn.fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
    r0 = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (r0, idx.ravel())), shape=(n, n))
    S = (A @ A.T).tocoo()
    keep = S.row < S.col
    r, c, s = S.row[keep], S.col[keep], S.data[keep]
    w = s / (2 * k - s)
    m = w >= 1 / 15
    g = ig.Graph(n=n, edges=list(zip(r[m].tolist(), c[m].tolist())), edge_attrs={"weight": w[m].tolist()})
    print(f"snn edges: {int(m.sum())}", flush=True)

    scan = {}
    best = None
    for res in RES_SCAN:
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition,
            weights="weight", resolution_parameter=res, seed=42)
        cnt = len(set(part.membership))
        scan[str(res)] = {"clusters": cnt, "modularity": round(float(part.modularity), 4)}
        print(f"res {res}: {cnt} clusters, modularity {part.modularity:.4f}", flush=True)
        if best is None or abs(cnt - TARGET) < abs(best[1] - TARGET):
            best = (res, cnt, np.array(part.membership))
    res, cnt, labels = best
    print(f"chosen res {res}: {cnt} clusters", flush=True)
    np.save(DATA / "leiden_labels_subset.npy", labels)
    (DATA / "subset_rows.json").write_text(json.dumps(rows.tolist()))

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    xy = reducer.fit_transform(Xp)
    print("umap done", flush=True)

    nn2 = NearestNeighbors(n_neighbors=11, metric="euclidean")
    idx2 = nn2.fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    consistency = float((labels[idx2] == labels[:, None]).mean())
    print(f"umap consistency: {consistency:.3f}", flush=True)

    base = [json.loads(l) for l in open(DATA / "points_v2.jsonl", encoding="utf-8")]
    with open(DATA / "points_subset.jsonl", "w", encoding="utf-8") as f:
        for j, i in enumerate(rows):
            q = dict(base[int(i)])
            q["x"] = float(xy[j, 0])
            q["y"] = float(xy[j, 1])
            q["cluster"] = int(labels[j])
            q["orig_cluster"] = int(orig[i])
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sizes = {str(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
    origin = {}
    for c in sorted(set(labels.tolist())):
        comp = Counter(int(orig[i]) for i in rows[labels == c])
        origin[str(c)] = {str(k): v for k, v in comp.most_common()}
    report = {
        "source_clusters": SOURCE_CLUSTERS,
        "docs": n,
        "pca_components": 20,
        "target_clusters": TARGET,
        "scan": scan,
        "chosen_resolution": res,
        "clusters": cnt,
        "umap_label_consistency": round(consistency, 3),
        "sizes": sizes,
        "origin_breakdown": origin,
    }
    (OUT / "subset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote points_subset.jsonl + subset_report.json", flush=True)


if __name__ == "__main__":
    main()
