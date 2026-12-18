"""Neighbour-contrast decoding of cluster centroids.

For each cluster, take its centroid minus the mean of its K nearest other
centroids (cosine), then rank all EmbeddingGemma-2 vocabulary tokens by
cosine similarity to that contrast direction. Subtracting neighbours
(rather than the global mean) removes components shared with similar
clusters (e.g. "is a YouTube video"), leaving what distinguishes this
cluster from its closest peers.

Outputs: output/contrast_decode.md, data/contrast_decode.json
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
K_NEIGHBORS = 3
TOP_N = 25

X = np.load(DATA / "embeddings_full.npy")  # (39375, 768) L2-normalized
labels = np.load(DATA / "leiden_labels.npy")
texts = json.loads((DATA / "vocab_texts.json").read_text())
clusters = sorted(set(labels.tolist()))
print(f"{len(X)} docs, {len(clusters)} clusters")

centroids = {}
for c in clusters:
    centroids[c] = X[labels == c].mean(axis=0)
C = np.stack([centroids[c] for c in clusters])
Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
sim = Cn @ Cn.T
np.fill_diagonal(sim, -np.inf)

directions = {}
for i, c in enumerate(clusters):
    nn = np.argsort(-sim[i])[:K_NEIGHBORS]
    contrast = C[i] - C[nn].mean(axis=0)
    directions[c] = contrast / np.linalg.norm(contrast)
    print(f"cluster {c}: neighbours {[clusters[j] for j in nn]}")

# Rank tokens per direction, chunked over the vocabulary store.
D = np.stack([directions[c] for c in clusters])  # (73, 768)
best: dict[int, list[tuple[float, str]]] = {c: [] for c in clusters}
for npy in sorted((DATA / "vocab_store").glob("chunk_*.npy")):
    W = np.load(npy).astype(np.float32)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = D @ W.T  # (73, chunk)
    offset = int(npy.stem.split("_")[1]) * W.shape[0]
    for i, c in enumerate(clusters):
        top = np.argsort(-S[i])[:TOP_N]
        for j in top:
            best[c].append((float(S[i, j]), texts[offset + int(j)]))
    print(f"  {npy.name} done", flush=True)

result = {}
for c in clusters:
    seen: dict[str, float] = {}
    for score, text in sorted(best[c], key=lambda p: -p[0]):
        t = text.strip()
        if t and (t not in seen or score > seen[t]):
            seen[t] = score
    ranked = sorted(seen.items(), key=lambda p: -p[1])[:TOP_N]
    result[c] = [{"token": t, "sim": round(s, 4)} for t, s in ranked]

(DATA / "contrast_decode.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
sizes = {c: int((labels == c).sum()) for c in clusters}
lines = ["# 近傍クラスタとの差分デコード", "",
         f"各クラスタの重心から、コサイン近傍{K_NEIGHBORS}クラスタの重心平均を引いた方向を語彙でデコード。", ""]
for c in clusters:
    toks = ", ".join(f"{r['token']} ({r['sim']:.2f})" for r in result[c][:15])
    lines.append(f"## クラスタ{c}（{sizes[c]}件）")
    lines.append(toks)
    lines.append("")
(OUT / "contrast_decode.md").write_text("\n".join(lines))
print("wrote output/contrast_decode.md")
