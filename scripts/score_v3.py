"""Score the current leiden_labels_v2.npy against embeddings_v2.npy
with the same silhouette protocol as improve_loop.py (cosine, fixed
6,000-point sample, seed 42) and write output/v3_score.json."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def main():
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(42)
    urls = json.loads((DATA / "emb_urls.json").read_text())
    n = len(urls)
    sample_idx = rng.choice(n, size=min(6000, n), replace=False)
    X = np.load(DATA / "embeddings_v2.npy").astype(np.float32)
    labels = np.load(DATA / "leiden_labels_v2.npy")
    sil = float(silhouette_score(X[sample_idx], labels[sample_idx], metric="cosine"))
    tweets = 0
    tw_path = DATA / "tweet_texts.jsonl"
    if tw_path.exists():
        for line in open(tw_path, encoding="utf-8"):
            if '"error"' not in line:
                tweets += 1
    result = {
        "silhouette_v3": round(sil, 4),
        "clusters": len(set(labels.tolist())),
        "tweets_fetched_ok": tweets,
        "baseline_v1_silhouette": 0.0647,
        "v2_without_tweets_silhouette": 0.0542,
    }
    (OUT / "v3_score.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
