"""Re-cluster the subset of the rescued corpus whose ORIGINAL v3
cluster was in {0,5,6,8,9,10} (same membership rule as
cluster_subset.py, minus the excluded records), with the same
pipeline at a fixed Leiden res 0.5. Writes
data/leiden_labels_subset_rescue.npy, data/subset_rows_rescue.json
(indices into the rescue corpus), data/points_subset_rescue.jsonl
and output/rescue_subset_report.json.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
SOURCE_CLUSTERS = [0, 5, 6, 8, 9, 10]
RES = 0.5


def main() -> None:
    import igraph as ig
    import leidenalg
    import umap
    from scipy import sparse
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    X = np.load(DATA / "embeddings_rescue.npy").astype(np.float32)
    kept_urls = json.loads((DATA / "emb_urls_rescue.json").read_text())
    orig_urls = json.loads((DATA / "emb_urls.json").read_text())
    orig_labels = np.load(DATA / "leiden_labels_v2.npy")
    orig_of = {u: int(orig_labels[i]) for i, u in enumerate(orig_urls)}

    rows = np.array([i for i, u in enumerate(kept_urls)
                     if orig_of.get(u) in SOURCE_CLUSTERS])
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

    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=RES, seed=42)
    labels = np.array(part.membership)
    cnt = len(set(labels.tolist()))
    modularity = float(part.modularity)
    print(f"res {RES}: {cnt} clusters, modularity {modularity:.4f}", flush=True)
    np.save(DATA / "leiden_labels_subset_rescue.npy", labels)
    (DATA / "subset_rows_rescue.json").write_text(json.dumps(rows.tolist()))

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    xy = reducer.fit_transform(Xp)
    print("umap done", flush=True)

    nn2 = NearestNeighbors(n_neighbors=11, metric="euclidean")
    idx2 = nn2.fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    consistency = float((labels[idx2] == labels[:, None]).mean())
    print(f"umap consistency: {consistency:.3f}", flush=True)

    base = [json.loads(l) for l in open(DATA / "points_rescue.jsonl", encoding="utf-8")]
    with open(DATA / "points_subset_rescue.jsonl", "w", encoding="utf-8") as f:
        for j, i in enumerate(rows):
            q = dict(base[int(i)])
            q["x"] = float(xy[j, 0])
            q["y"] = float(xy[j, 1])
            q["cluster"] = int(labels[j])
            q["orig_cluster"] = orig_of[kept_urls[int(i)]]
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sizes = {str(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
    origin = {}
    for c in sorted(set(labels.tolist())):
        comp = Counter(orig_of[kept_urls[int(i)]] for i in rows[labels == c])
        origin[str(c)] = {str(k): v for k, v in comp.most_common()}
    report = {
        "source_clusters": SOURCE_CLUSTERS,
        "docs": n,
        "pca_components": 20,
        "resolution": RES,
        "clusters": cnt,
        "modularity": round(modularity, 4),
        "umap_label_consistency": round(consistency, 3),
        "sizes": sizes,
        "origin_breakdown": origin,
    }
    (OUT / "rescue_subset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote points_subset_rescue.jsonl + rescue_subset_report.json", flush=True)


if __name__ == "__main__":
    main()
