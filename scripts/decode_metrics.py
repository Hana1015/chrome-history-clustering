"""Decode cluster directions with three different metrics.

For both direction types used so far (distinct = centroid - global mean,
contrast = centroid - mean of 3 nearest centroids), rank the model
vocabulary by:
  - cosine similarity (baseline)
  - Manhattan (L1) distance to the unit-normalized direction
  - 1 - Pearson correlation (cosine of mean-centered vectors)

Outputs output/decode_metrics.md and data/decode_metrics.json.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
TOPK = 15


def load_vocab():
    chunks, ids = [], []
    for npy in sorted((DATA / "vocab_store").glob("chunk_*.npy")):
        chunks.append(np.load(npy))
        ids.extend(json.loads(npy.with_suffix(".json").read_text()))
    V = np.concatenate(chunks).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    texts = json.loads((DATA / "vocab_texts.json").read_text())
    assert len(texts) == len(V) == len(ids)
    return V, texts


def topk_by_score(scores, texts, k, largest=True):
    idx = np.argpartition(-scores, k)[:k] if largest else np.argpartition(scores, k)[:k]
    idx = idx[np.argsort(-scores[idx])] if largest else idx[np.argsort(scores[idx])]
    seen, out = set(), []
    for i in idx:
        t = texts[int(i)].strip()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append((t, float(scores[int(i)])))
    return out


def rank_all(V, Vc, d, texts):
    """Vc: mean-centered vocab rows (not normalized). Returns dict of rankings."""
    res = {}
    dn = np.linalg.norm(d) + 1e-9
    du = d / dn
    res["cosine"] = topk_by_score(V @ du, texts, TOPK * 3, largest=True)[:TOPK]
    # Manhattan: chunked L1 distance to the unit direction
    dists = np.empty(len(V), dtype=np.float32)
    for i in range(0, len(V), 8192):
        dists[i : i + 8192] = np.abs(V[i : i + 8192] - du).sum(axis=1)
    res["manhattan"] = topk_by_score(dists, texts, TOPK * 3, largest=False)[:TOPK]
    # Correlation: cosine between mean-centered vectors
    dc = d - d.mean()
    dc = dc / (np.linalg.norm(dc) + 1e-9)
    Vcn = Vc / (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-9)
    res["corr"] = topk_by_score(Vcn @ dc.astype(np.float32), texts, TOPK * 3, largest=True)[:TOPK]
    return res


def main():
    X = np.load(DATA / "embeddings_full.npy").astype(np.float32)
    labels = np.load(DATA / "leiden_labels.npy")
    clusters = sorted(set(labels.tolist()))
    centroids = np.stack([X[labels == c].mean(axis=0) for c in clusters])
    C = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
    sim = C @ C.T
    np.fill_diagonal(sim, -np.inf)
    nearest = np.argsort(-sim, axis=1)[:, :3]

    V, texts = load_vocab()
    Vc = V - V.mean(axis=1, keepdims=True)

    results = {}
    jacc = {"distinct": {"manhattan": [], "corr": []}, "contrast": {"manhattan": [], "corr": []}}
    for ci, c in enumerate(clusters):
        dirs = {
            "distinct": centroids[ci] - centroids.mean(axis=0),
            "contrast": centroids[ci] - centroids[nearest[ci]].mean(axis=0),
        }
        results[str(c)] = {}
        for name, d in dirs.items():
            r = rank_all(V, Vc, d.astype(np.float32), texts)
            results[str(c)][name] = r
            base = {t for t, _ in r["cosine"]}
            for m in ("manhattan", "corr"):
                other = {t for t, _ in r[m]}
                jacc[name][m].append(len(base & other) / max(1, len(base | other)))
        if ci % 20 == 0:
            print(f"cluster {c} done", flush=True)

    (DATA / "decode_metrics.json").write_text(json.dumps(results, ensure_ascii=False))
    lines = ["# 距離指標の比較（contrast方向・上位15語）", ""]
    for name in ("distinct", "contrast"):
        for m in ("manhattan", "corr"):
            lines.append(
                f"- {name}方向: cosine と {m} の top15 Jaccard 平均 = {np.mean(jacc[name][m]):.2f}"
            )
    lines.append("")
    for c in clusters:
        r = results[str(c)]["contrast"]
        n = int((labels == c).sum())
        lines.append(f"## クラスタ{c}（{n}件）")
        for m, label in (("cosine", "cosine"), ("manhattan", "Manhattan"), ("corr", "1-相関")):
            words = ", ".join(f"{t} ({s:.2f})" for t, s in r[m])
            lines.append(f"- {label}: {words}")
        lines.append("")
    OUT.mkdir(exist_ok=True)
    (OUT / "decode_metrics.md").write_text("\n".join(lines))
    print("wrote output/decode_metrics.md")


if __name__ == "__main__":
    main()
