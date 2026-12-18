"""Re-cluster the subset of the subtitle-integrated corpus that
succeeds the current production subset. Selection: subs overall
clusters whose points were >=50% members of the current subset
(points_subset_centered.jsonl, 17,232 points) by URL -- the same
majority-overlap rule that produced {0,3,4,5,7,8,27,38} for the
centered build. Same pipeline as cluster_subset_centered.py at a
fixed Leiden res 0.5, on embeddings_subs_centered.npy. Writes
data/leiden_labels_subset_subs.npy, data/subset_rows_subs.json,
data/points_subset_subs.jsonl (orig_cluster = subs overall cluster)
and output/subcluster_subs_report.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
RES = 0.5
THRESH = 0.5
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
    new_labels = np.load(DATA / "leiden_labels_subs.npy")
    urls = json.loads((DATA / "emb_urls_subs.json").read_text())

    prev_urls = set()
    for l in open(DATA / "points_subset_centered.jsonl", encoding="utf-8"):
        prev_urls.add(json.loads(l)["url"])
    print(f"previous subset membership: {len(prev_urls)} urls", flush=True)

    fractions = {}
    for c in sorted(set(new_labels.tolist())):
        idx = np.where(new_labels == c)[0]
        frac = float(np.mean([urls[int(i)] in prev_urls for i in idx])) if len(idx) else 0.0
        fractions[int(c)] = (frac, int(len(idx)))
    for c, (frac, size) in sorted(fractions.items(), key=lambda kv: -kv[1][0]):
        print(f"subs cluster {c}: size {size}, prev-subset fraction {frac:.3f}", flush=True)
    source_clusters = [c for c, (frac, _) in fractions.items() if frac >= THRESH]
    print(f"selected source clusters (>= {THRESH}): {source_clusters}", flush=True)

    rows = np.array([i for i in range(len(new_labels))
                     if int(new_labels[i]) in source_clusters])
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
    np.save(DATA / "leiden_labels_subset_subs.npy", labels)
    (DATA / "subset_rows_subs.json").write_text(json.dumps(rows.tolist()))

    sil = silhouette6k(Xs, labels)
    print(f"silhouette (6k sample, cosine, centered space): {sil:.4f}", flush=True)

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    xy = reducer.fit_transform(Xp)
    print("umap done", flush=True)

    nn2 = NearestNeighbors(n_neighbors=11, metric="euclidean")
    idx2 = nn2.fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    consistency = float((labels[idx2] == labels[:, None]).mean())
    print(f"umap consistency: {consistency:.3f}", flush=True)

    base = [json.loads(l) for l in open(DATA / "points_subs.jsonl", encoding="utf-8")]
    with open(DATA / "points_subset_subs.jsonl", "w", encoding="utf-8") as f:
        for j, i in enumerate(rows):
            q = dict(base[int(i)])
            q["x"] = float(xy[j, 0])
            q["y"] = float(xy[j, 1])
            q["cluster"] = int(labels[j])
            q["orig_cluster"] = int(new_labels[int(i)])
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sizes = {str(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
    origin = {}
    for c in sorted(set(labels.tolist())):
        comp = Counter(int(new_labels[int(i)]) for i in rows[labels == c])
        origin[str(c)] = {str(k): v for k, v in comp.most_common()}
    report = {
        "source_clusters_subs_overall": source_clusters,
        "selection_rule": "subs overall clusters whose points were >=50% members of the previous subset (points_subset_centered.jsonl) by URL",
        "selection_fractions": {str(c): [round(f, 3), s] for c, (f, s) in fractions.items()},
        "docs": n,
        "pca_components": 20,
        "resolution": RES,
        "clusters": cnt,
        "modularity": round(modularity, 4),
        "silhouette_6k_cosine": round(sil, 4),
        "umap_label_consistency": round(consistency, 3),
        "sizes": sizes,
        "origin_breakdown": origin,
    }
    (OUT / "subcluster_subs_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote points_subset_subs.jsonl + subcluster_subs_report.json", flush=True)


if __name__ == "__main__":
    main()
