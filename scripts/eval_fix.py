"""Follow-up to improve_loop.py: its RES_SCAN [0.4..1.0] missed the region
where ~30-42 clusters live (the v2 run used res 0.3), so the v2 labels
themselves were never scored. This script:
1. scores the existing v2 labels (PCA20/res0.3, 42 clusters),
2. runs a corrected resolution scan [0.2, 0.25, 0.3, 0.35, 0.4] for
   pca20/pca50 (k=20) on embeddings_v2, closest-to-30 within 20-45,
and appends results to output/improve_results.jsonl, updating
output/improve_report.json if a new best appears.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
SAMPLE_N = 6000
SEED = 42


def silhouette_sample(X, labels, sample_idx):
    from sklearn.metrics import silhouette_score

    ls = labels[sample_idx]
    if len(set(ls.tolist())) < 2:
        return -1.0
    return float(silhouette_score(X[sample_idx], ls, metric="cosine"))


def main():
    rng = np.random.default_rng(SEED)
    urls = json.loads((DATA / "emb_urls.json").read_text())
    n = len(urls)
    sample_idx = rng.choice(n, size=min(SAMPLE_N, n), replace=False)
    X = np.load(DATA / "embeddings_v2.npy").astype(np.float32)

    report = json.loads((OUT / "improve_report.json").read_text())
    base_sil = report["baseline_silhouette"]
    target = report["target_silhouette"]

    labels_v2 = np.load(DATA / "leiden_labels_v2.npy")
    sil_v2 = silhouette_sample(X, labels_v2, sample_idx)
    rec = {"feat": "v2", "prep": "pca20", "k": 20, "res": 0.3, "clusters": len(set(labels_v2.tolist())),
           "silhouette": round(sil_v2, 4), "note": "existing v2 labels, scored post-hoc"}
    print(rec, flush=True)
    with open(OUT / "improve_results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")

    best_sil = report["best"]["silhouette"]
    best_cfg = report["best"]["config"]
    best_cnt = report["best"]["clusters"]
    if sil_v2 > best_sil:
        best_sil, best_cfg = sil_v2, "v2/pca20/k20/res0.3 (42 clusters)"
        best_cnt = len(set(labels_v2.tolist()))
        np.save(DATA / "labels_best.npy", labels_v2)

    from improve_loop import prep, snn_graph

    for prep_name in ("pca20", "pca50"):
        Xp = prep(X, prep_name)
        g = snn_graph(Xp, 20)
        import leidenalg

        best = None
        for res in (0.2, 0.25, 0.3, 0.35, 0.4):
            part = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                weights="weight", resolution_parameter=res, seed=SEED)
            labels = np.array(part.membership)
            cnt = len(set(labels.tolist()))
            if 20 <= cnt <= 45 and (best is None or abs(cnt - 30) < abs(best[1] - 30)):
                best = (abs(cnt - 30), cnt, res, labels, float(part.modularity))
        if best is None:
            print(f"{prep_name}: no res in 20-45", flush=True)
            continue
        _, cnt, res, labels, mod = best
        sil = silhouette_sample(X, labels, sample_idx)
        rec = {"feat": "v2", "prep": prep_name, "k": 20, "res": res, "clusters": cnt,
               "modularity": round(mod, 4), "silhouette": round(sil, 4)}
        print(rec, flush=True)
        with open(OUT / "improve_results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if sil > best_sil:
            best_sil = sil
            best_cfg = f"v2/{prep_name}/k20/res{res} ({cnt} clusters)"
            best_cnt = cnt
            np.save(DATA / "labels_best.npy", labels)

    report["best"] = {"config": best_cfg, "silhouette": round(best_sil, 4),
                      "factor_vs_baseline": round(best_sil / base_sil, 2) if base_sil > 0 else None,
                      "clusters": best_cnt}
    report["reached_double"] = bool(best_sil >= target)
    (OUT / "improve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
