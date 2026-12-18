"""Feature experiments, stage 1: vector-side transforms of the
production embeddings (embeddings_plus.npy). No re-embedding.
Variants: center (subtract corpus mean), abtt1 / abtt3 (remove the
top-1 / top-3 principal components, "all-but-the-top"), center_abtt1.
Each variant is re-clustered with the standard pipeline and scored
with the project silhouette protocol against its own labels.
Results are written progressively to output/feat_stage1_report.json.
"""

import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feat_lib import DATA, cluster_pipeline, silhouette6k  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "output"
REPORT = OUT / "feat_stage1_report.json"


def renorm(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    from sklearn.decomposition import PCA

    X = np.load(DATA / "embeddings_plus.npy").astype(np.float32)
    labels_prod = np.load(DATA / "leiden_labels_plus.npy")
    report = {}
    if REPORT.exists():
        report = json.loads(REPORT.read_text())

    if "baseline_production" not in report:
        sil = silhouette6k(X, labels_prod)
        report["baseline_production"] = {
            "silhouette": round(sil, 4), "clusters": 42, "modularity": 0.8812,
            "note": "production labels (leiden_labels_plus) on embeddings_plus",
        }
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"baseline_production: silhouette {sil:.4f}", flush=True)

    mean = X.mean(axis=0, keepdims=True)
    pca = PCA(n_components=3, random_state=42).fit(X)
    comps = pca.components_  # (3, 768)

    def abtt(Xin, k):
        Y = Xin.copy()
        for i in range(k):
            v = comps[i]
            Y = Y - np.outer(Y @ v, v)
        return renorm(Y)

    variants = {
        "center": lambda: renorm(X - mean),
        "abtt1": lambda: abtt(X, 1),
        "abtt3": lambda: abtt(X, 3),
        "center_abtt1": lambda: abtt((X - mean).astype(np.float32), 1),
    }
    for name, fn in variants.items():
        if name in report:
            print(f"{name}: already scored, skip", flush=True)
            continue
        Xv = fn()
        labels, mod, cnt = cluster_pipeline(Xv)
        sil = silhouette6k(Xv, labels)
        report[name] = {"silhouette": round(sil, 4), "clusters": cnt,
                        "modularity": round(mod, 4)}
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"{name}: silhouette {sil:.4f}, clusters {cnt}, modularity {mod:.4f}", flush=True)
    print("STAGE1 DONE", flush=True)


if __name__ == "__main__":
    main()
