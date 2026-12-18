"""Neighbour-contrast decoding for the v3 clustering
(embeddings_v2.npy + leiden_labels_v2.npy). Same method as
contrast_decode.py (centroid minus mean of 3 nearest centroids, tokens
ranked by cosine). Writes data/contrast_decode_v3.json with the top-25
tokens and the top similarity per cluster (for catch-all detection).
Skips if the output already exists.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
K_NEIGHBORS = 3
TOP_N = 25

out_path = DATA / "contrast_decode_v3.json"
if out_path.exists():
    print("contrast_decode_v3.json already exists, skipping")
    raise SystemExit

X = np.load(DATA / "embeddings_v2.npy")
labels = np.load(DATA / "leiden_labels_v2.npy")
texts = json.loads((DATA / "vocab_texts.json").read_text())
clusters = sorted(set(labels.tolist()))
print(f"{len(X)} docs, {len(clusters)} clusters", flush=True)

centroids = {c: X[labels == c].mean(axis=0) for c in clusters}
C = np.stack([centroids[c] for c in clusters])
Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
sim = Cn @ Cn.T
np.fill_diagonal(sim, -np.inf)

directions = {}
for i, c in enumerate(clusters):
    nn = np.argsort(-sim[i])[:K_NEIGHBORS]
    contrast = C[i] - C[nn].mean(axis=0)
    directions[c] = contrast / np.linalg.norm(contrast)
    print(f"cluster {c}: neighbours {[clusters[j] for j in nn]}", flush=True)

D = np.stack([directions[c] for c in clusters])
best = {c: [] for c in clusters}
for npy in sorted((DATA / "vocab_store").glob("chunk_*.npy")):
    W = np.load(npy).astype(np.float32)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = D @ W.T  # (n_clusters, chunk)
    offset = int(npy.stem.split("_")[1]) * W.shape[0]
    for i, c in enumerate(clusters):
        top = np.argsort(-S[i])[:TOP_N]
        for j in top:
            best[c].append((float(S[i, j]), texts[offset + int(j)]))
    print(f"{npy.name} done", flush=True)

result = {}
for c in clusters:
    seen = {}
    for score, text in sorted(best[c], key=lambda p: -p[0]):
        t = text.strip()
        if t and (t not in seen or score > seen[t]):
            seen[t] = score
    ranked = sorted(seen.items(), key=lambda p: -p[1])[:TOP_N]
    result[str(c)] = [{"token": t, "sim": round(s, 4)} for t, s in ranked]
out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
for c in clusters:
    top = result[str(c)][0]
    print(f"cluster {c}: top {top['token']} ({top['sim']})")
print("wrote", out_path)
