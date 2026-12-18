"""Clustering-quality improvement loop (user instruction 2026-12-04):
try feature-engineering and clustering-condition variants until the
quality doubles the current clustering, or the candidate set is
exhausted.

Quality = silhouette score (cosine, fixed 6,000-point sample, seed 42)
in the 768-dim embedding space. Baseline = the current v1 clustering
(embeddings_full + leiden_labels.npy). Constraints for a valid config:
20-45 clusters, largest cluster <= 40% of points, no noise label.

Every trial is appended to output/improve_results.jsonl. The best
config's labels/points go to data/labels_best.npy,
data/points_best.jsonl and output/improve_report.json.
"""

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
SAMPLE_N = 6000
SEED = 42
RES_SCAN = [0.4, 0.55, 0.7, 0.85, 1.0]


def silhouette_sample(X, labels, sample_idx):
    from sklearn.metrics import silhouette_score

    ls = labels[sample_idx]
    if len(set(ls.tolist())) < 2:
        return -1.0
    return float(silhouette_score(X[sample_idx], ls, metric="cosine"))


def snn_graph(Xp, k):
    from scipy import sparse
    from sklearn.neighbors import NearestNeighbors
    import igraph as ig

    n = Xp.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    idx = nn.fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (rows, idx.ravel())), shape=(n, n))
    S = (A @ A.T).tocoo()
    keep = S.row < S.col
    r, c, s = S.row[keep], S.col[keep], S.data[keep]
    w = s / (2 * k - s)
    m = w >= 1 / 15
    return ig.Graph(n=n, edges=list(zip(r[m].tolist(), c[m].tolist())), edge_attrs={"weight": w[m].tolist()})


def leiden_pick(g, target=30):
    import leidenalg

    best = None
    for res in RES_SCAN:
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition,
            weights="weight", resolution_parameter=res, seed=SEED)
        labels = np.array(part.membership)
        cnt = len(set(labels.tolist()))
        if 20 <= cnt <= 45:
            score = abs(cnt - target)
            if best is None or score < best[0]:
                best = (score, res, labels, float(part.modularity))
    return best


def prep(X, name):
    from sklearn.decomposition import PCA

    if name == "pca20":
        return PCA(n_components=20, random_state=SEED).fit_transform(X)
    if name == "pca30":
        return PCA(n_components=30, random_state=SEED).fit_transform(X)
    if name == "pca50":
        return PCA(n_components=50, random_state=SEED).fit_transform(X)
    if name == "pca50w":
        return PCA(n_components=50, whiten=True, random_state=SEED).fit_transform(X)
    if name == "abtt50":
        Xc = X - X.mean(axis=0, keepdims=True)
        pcs = PCA(n_components=3, random_state=SEED).fit(Xc).components_
        Xc = Xc - (Xc @ pcs.T) @ pcs
        return PCA(n_components=50, random_state=SEED).fit_transform(Xc)
    raise ValueError(name)


def main():
    rng = np.random.default_rng(SEED)
    urls = json.loads((DATA / "emb_urls.json").read_text())
    n = len(urls)
    sample_idx = rng.choice(n, size=min(SAMPLE_N, n), replace=False)

    X1 = np.load(DATA / "embeddings_full.npy").astype(np.float32)
    labels_v1 = np.load(DATA / "leiden_labels.npy")
    base_sil = silhouette_sample(X1, labels_v1, sample_idx)
    target = 2 * base_sil
    print(f"baseline v1 silhouette: {base_sil:.4f} -> target {target:.4f}", flush=True)

    feats = {"v1": X1}
    v2_path = DATA / "embeddings_v2.npy"
    if v2_path.exists():
        feats["v2"] = np.load(v2_path).astype(np.float32)
        print("feature sets: v1 + v2 (tweet-patched)", flush=True)

    results_path = OUT / "improve_results.jsonl"
    best = {"silhouette": base_sil, "config": "baseline v1 (pca50/k20/res0.8)", "labels": labels_v1, "prep_space": None, "feat": "v1"}
    reached = False

    rounds = [
        [("v2", "pca20", 20), ("v2", "pca50", 20), ("v1", "pca20", 20)],
        [("v2", "pca30", 20), ("v2", "pca50w", 20), ("v2", "abtt50", 20), ("v1", "pca50w", 20)],
        None,  # filled dynamically: best prep with k=15 and k=30
    ]
    for ri, configs in enumerate(rounds):
        if configs is None:
            bf, bp, _ = best["config"].split(" ")[0], best.get("prep_name"), None
            feat_name = best["feat"]
            prep_name = best.get("prep_name") or "pca50"
            configs = [(feat_name, prep_name, 15), (feat_name, prep_name, 30)]
        for feat_name, prep_name, k in configs:
            if feat_name not in feats:
                continue
            t0 = time.time()
            X = feats[feat_name]
            Xp = prep(X, prep_name)
            g = snn_graph(Xp, k)
            picked = leiden_pick(g)
            if picked is None:
                rec = {"feat": feat_name, "prep": prep_name, "k": k, "note": "no res in 20-45 clusters"}
                print(rec, flush=True)
                with open(results_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                continue
            _, res, labels, mod = picked
            cnt = len(set(labels.tolist()))
            largest = float(np.bincount(labels).max()) / n
            sil = silhouette_sample(X, labels, sample_idx) if largest <= 0.40 else -1.0
            rec = {"feat": feat_name, "prep": prep_name, "k": k, "res": res,
                   "clusters": cnt, "modularity": round(mod, 4),
                   "silhouette": round(sil, 4), "largest_share": round(largest, 3),
                   "secs": round(time.time() - t0)}
            print(rec, flush=True)
            with open(results_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if sil > best["silhouette"]:
                best = {"silhouette": sil, "config": f"{feat_name}/{prep_name}/k{k}/res{res}",
                        "labels": labels, "prep_space": Xp, "feat": feat_name,
                        "prep_name": prep_name, "clusters": cnt, "modularity": mod}
                print(f"  new best: {best['config']} sil={sil:.4f}", flush=True)
            if best["silhouette"] >= target:
                reached = True
                print("target reached", flush=True)
                break
        if reached:
            break

    # write best result with display coordinates
    labels = best["labels"]
    np.save(DATA / "labels_best.npy", labels)
    if best["prep_space"] is not None:
        import umap

        xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=SEED).fit_transform(best["prep_space"])
    else:
        base_points = [json.loads(l) for l in open(DATA / "points.jsonl", encoding="utf-8")]
        xy = np.array([[p["x"], p["y"]] for p in base_points])
    base_points = [json.loads(l) for l in open(DATA / "points.jsonl", encoding="utf-8")]
    with open(DATA / "points_best.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(base_points):
            q = dict(p)
            q["x"] = float(xy[i, 0])
            q["y"] = float(xy[i, 1])
            q["cluster"] = int(labels[i])
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    report = {
        "baseline_silhouette": round(base_sil, 4),
        "target_silhouette": round(target, 4),
        "reached_double": bool(best["silhouette"] >= target),
        "best": {"config": best["config"], "silhouette": round(best["silhouette"], 4),
                 "factor_vs_baseline": round(best["silhouette"] / base_sil, 2) if base_sil > 0 else None,
                 "clusters": best.get("clusters", len(set(labels.tolist()))),
                 "modularity": best.get("modularity")},
    }
    (OUT / "improve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
