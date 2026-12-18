"""Profile clusters with the trained SAE features.

Each feature direction is decoded against the model vocabulary (top
tokens by cosine). Each cluster is ranked by feature specificity:
mean activation in the cluster minus the corpus-wide mean activation.

Outputs: output/sae_clusters.md, data/sae/feature_tokens.json
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
SAE = DATA / "sae"

dec = np.load(SAE / "decoder.npy")  # (D, 768) unit-norm
profiles = np.load(SAE / "cluster_profiles.npy")  # (73, D)
topdocs = np.load(SAE / "feature_topdocs.npy")  # (D, 20)
labels = np.load(DATA / "leiden_labels.npy")
texts = json.loads((DATA / "vocab_texts.json").read_text())
meta = [json.loads(line) for line in open(DATA / "doc_meta.jsonl")]
clusters = sorted(set(labels.tolist()))
D = dec.shape[0]
print(f"{D} features, {len(clusters)} clusters")

# Decode every feature against the vocabulary, chunked.
feat_tokens: dict[int, list[dict]] = {}
for npy in sorted((DATA / "vocab_store").glob("chunk_*.npy")):
    W = np.load(npy).astype(np.float32)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = dec @ W.T
    offset = int(npy.stem.split("_")[1]) * W.shape[0]
    for j in range(D):
        top = np.argsort(-S[j])[:10]
        cur = feat_tokens.setdefault(j, [])
        cur.extend(
            {"token": texts[offset + int(t)].strip(), "sim": float(S[j, t])} for t in top
        )
    print(f"  {npy.name} done", flush=True)
for j in range(D):
    seen: dict[str, float] = {}
    for r in feat_tokens[j]:
        if r["token"] and (r["token"] not in seen or r["sim"] > seen[r["token"]]):
            seen[r["token"]] = r["sim"]
    feat_tokens[j] = [
        {"token": t, "sim": round(s, 3)}
        for t, s in sorted(seen.items(), key=lambda p: -p[1])[:10]
    ]
(SAE / "feature_tokens.json").write_text(json.dumps(feat_tokens, ensure_ascii=False))

global_mean = profiles.mean(axis=0)
specificity = profiles - global_mean[None, :]
sizes = {c: int((labels == c).sum()) for c in clusters}
lines = ["# SAE特徴によるクラスタプロファイル", "",
         "特徴の固有性 = クラスタ内平均活性 − 全クラスタ平均活性。各特徴は語彙デコードと強発火文書で表示。", ""]
for ci, c in enumerate(clusters):
    top_feats = np.argsort(-specificity[ci])[:8]
    lines.append(f"## クラスタ{c}（{sizes[c]}件）")
    for j in top_feats:
        toks = ", ".join(r["token"] for r in feat_tokens[int(j)][:6])
        docs = " / ".join(meta[d]["title"][:40] for d in topdocs[j][:3])
        lines.append(f"- 特徴{j}（活性 {profiles[ci][j]:.2f}）: {toks}")
        lines.append(f"  - 例: {docs}")
    lines.append("")
(OUT / "sae_clusters.md").write_text("\n".join(lines))
print("wrote output/sae_clusters.md")
