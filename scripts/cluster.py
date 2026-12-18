#!/usr/bin/env python3
"""Merge embedding chunks, then cluster the Seurat way: PCA -> kNN graph
-> SNN graph (Jaccard of neighbor sets, pruned at 1/15) -> Leiden
(resolution 0.8). UMAP for display runs on the same PCA space.

Outputs:
  data/points.jsonl        {url, title, domain, x, y, cluster, visits, last}
  data/cluster_labels.json {cluster_id: {label, terms, size, examples}}
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main() -> None:
    import umap
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    full = DATA / "embeddings_full.npy"
    if full.exists():
        X = np.load(full)
        urls = json.load(open(DATA / "emb_urls.json", encoding="utf-8"))
    else:
        chunks = sorted((DATA / "emb_store").glob("chunk_*.npy"))
        embs, urls = [], []
        for cf in chunks:
            embs.append(np.load(cf))
            urls += json.load(open(cf.with_suffix(".json"),
                              encoding="utf-8"))
        X = np.concatenate(embs)
    print(f"embeddings: {X.shape}", flush=True)

    meta = {}
    for l in open(DATA / "texts.jsonl", encoding="utf-8"):
        r = json.loads(l)
        meta[r["url"]] = r

    # PCA 768 -> 50 (cached), the Seurat "dims" everything else uses.
    # (An earlier HDBSCAN attempt with metric="cosine" on the raw matrix
    # tried to allocate a 42943x42943 float64 distance matrix, 13.7 GiB,
    # and died; the graph-based route below never builds one.)
    pca_path = DATA / "pca50.npy"
    if pca_path.exists():
        X50 = np.load(pca_path)
        if X50.shape != (len(urls), 50):
            X50 = None
    else:
        X50 = None
    if X50 is None:
        X50 = PCA(n_components=50, random_state=42).fit_transform(X)
        np.save(pca_path, X50)
    print(f"pca50: {X50.shape}", flush=True)

    # UMAP on the PCA space (cached so reruns skip the fit).
    xy_path = DATA / "umap_xy_nn30.npy"
    if xy_path.exists():
        xy = np.load(xy_path)
        if xy.shape != (len(urls), 2):
            xy = None
    else:
        xy = None
    if xy is None:
        reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean",
                            random_state=42)
        xy = reducer.fit_transform(X50)
        np.save(xy_path, xy)
    print("umap done", flush=True)

    # Seurat-style graph clustering (cached): kNN (k=20) on the PCA space,
    # SNN weights = Jaccard overlap of neighbor sets, edges below 1/15
    # pruned (Seurat's FindNeighbors defaults), then Leiden at
    # resolution 0.8. (Seurat's default clusterer is Louvain; Leiden is
    # its better-behaved successor and, unlike the pure-Python Louvain
    # tried first, finishes in seconds.) Every point gets a cluster;
    # there is no noise label.
    labels_path = DATA / "leiden_labels.npy"
    if labels_path.exists():
        labels = np.load(labels_path)
        if labels.shape != (len(urls),):
            labels = None
    else:
        labels = None
    if labels is None:
        import igraph as ig
        import leidenalg
        from scipy import sparse

        n = X50.shape[0]
        k = 20
        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
        idx = nn.fit(X50).kneighbors(X50, return_distance=False)[:, 1:]
        rows = np.repeat(np.arange(n), k)
        A = sparse.csr_matrix(
            (np.ones(n * k, dtype=np.float32), (rows, idx.ravel())),
            shape=(n, n))
        S = (A @ A.T).tocoo()  # shared-neighbor counts
        keep = S.row < S.col
        r, c, s = S.row[keep], S.col[keep], S.data[keep]
        w = s / (2 * k - s)  # Jaccard
        m = w >= 1 / 15
        print(f"snn edges: {int(m.sum())}", flush=True)
        g = ig.Graph(n=n, edges=list(zip(r[m].tolist(), c[m].tolist())),
                     edge_attrs={"weight": w[m].tolist()})
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition,
            weights="weight", resolution_parameter=0.8, seed=42)
        labels = np.array(part.membership)
        np.save(labels_path, labels)
    print(f"clusters: {len(set(labels.tolist()))}", flush=True)

    # cluster labels from TF-IDF over titles + text leads
    docs, keys = [], []
    for u in urls:
        r = meta.get(u, {})
        title = (r.get("page_title") or r.get("title") or "")
        docs.append(title + " " + (r.get("text") or "")[:800])
        keys.append(u)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                          max_features=60000, sublinear_tf=True)
    tfidf = vec.fit_transform(docs)
    feats = np.array(vec.get_feature_names_out())

    label_info = {}
    for c in sorted(set(labels)):
        idx = np.where(labels == c)[0]
        if c == -1:
            continue
        centroid = X[idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        sims = X[idx] @ centroid
        top_local = idx[np.argsort(-sims)[:5]]
        examples = [(meta.get(urls[i], {}).get("page_title") or
                     meta.get(urls[i], {}).get("title") or urls[i])
                    for i in top_local]
        terms_w = np.asarray(tfidf[idx].mean(axis=0)).ravel()
        top_terms = [feats[i] for i in np.argsort(-terms_w)[:8]
                     if not re.fullmatch(r"[\s\W_]+", feats[i])]
        label_info[int(c)] = {
            "size": int(len(idx)),
            "terms": top_terms,
            "examples": examples,
            "label": " / ".join(examples[:2])[:60],
        }

    with open(DATA / "points.jsonl", "w", encoding="utf-8") as f:
        for i, u in enumerate(urls):
            r = meta.get(u, {})
            f.write(json.dumps({
                "url": u,
                "title": r.get("page_title") or r.get("title") or "",
                "domain": r.get("domain", ""),
                "x": float(xy[i][0]), "y": float(xy[i][1]),
                "cluster": int(labels[i]),
                "visits": r.get("visits", 1), "last": r.get("last", ""),
                "source": r.get("source", ""),
            }, ensure_ascii=False) + "\n")
    with open(DATA / "cluster_labels.json", "w", encoding="utf-8") as f:
        json.dump(label_info, f, ensure_ascii=False, indent=1)
    print("points and labels written")
    print("top clusters by size:")
    for c, info in sorted(label_info.items(),
                          key=lambda kv: -kv[1]["size"])[:15]:
        print(f"  #{c} ({info['size']}): {info['label']}")


if __name__ == "__main__":
    main()
