"""Re-cluster with PCA 20 and a Leiden resolution scan targeting ~30
clusters (user instruction 2026-12-04). Uses data/embeddings_v2.npy
(tweet contents patched in). Writes data/leiden_labels_v2.npy,
data/points_v2.jsonl and output/recluster_report.json.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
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
    urls = json.loads((DATA / "emb_urls.json").read_text())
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
    np.save(DATA / "leiden_labels_v2.npy", labels)

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    xy = reducer.fit_transform(Xp)
    print("umap done", flush=True)

    # UMAP-space label consistency: share of 10-NN (in xy) with same label
    nn2 = NearestNeighbors(n_neighbors=11, metric="euclidean")
    idx2 = nn2.fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    consistency = float((labels[idx2] == labels[:, None]).mean())
    print(f"umap consistency: {consistency:.3f}", flush=True)

    base_points = [json.loads(l) for l in open(DATA / "points.jsonl", encoding="utf-8")]
    assert len(base_points) == n and all(base_points[i]["url"] == urls[i] for i in range(n))
    with open(DATA / "points_v2.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(base_points):
            q = dict(p)
            q["x"] = float(xy[i, 0])
            q["y"] = float(xy[i, 1])
            q["cluster"] = int(labels[i])
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sizes = {str(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
    report = {
        "pca_components": 20,
        "target_clusters": TARGET,
        "scan": scan,
        "chosen_resolution": res,
        "clusters": cnt,
        "umap_label_consistency": round(consistency, 3),
        "sizes": sizes,
    }
    (OUT / "recluster_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote points_v2.jsonl + recluster_report.json", flush=True)


if __name__ == "__main__":
    main()
