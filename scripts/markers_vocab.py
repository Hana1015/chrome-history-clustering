"""Seurat-style marker identification with the model vocabulary as genes.

Analogy: gene = vocabulary token, cell = document, expression =
cos(doc_embedding, token_embedding). For every cluster x token:
  pct.1 / pct.2  fraction of docs with expression above the token's
                 corpus-wide mean (its detection threshold)
  avg_log2FC     log2(mean_in / mean_out), means floored at 1e-3
  p_val          Welch's t-test (normal approximation), from per-cluster
                 sums and sums of squares accumulated in one pass
  p_val_adj      Bonferroni over all vocabulary tokens

Outputs: output/markers_vocab.md (top markers per cluster),
         output/markers_vocab.csv (all rows passing the filters),
         data/markers_vocab.json
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
CHUNK = 2048
MIN_PCT = 0.10
MIN_LOG2FC = 0.10
MAX_PADJ = 0.05

X = np.load(DATA / "embeddings_full.npy").astype(np.float32)
labels = np.load(DATA / "leiden_labels.npy")
texts = json.loads((DATA / "vocab_texts.json").read_text())
clusters = sorted(set(labels.tolist()))
N = len(X)
print(f"{N} docs, {len(clusters)} clusters")

# Sort documents by cluster once; cluster sums become reduceat calls.
order = np.argsort(labels, kind="stable")
Xs = X[order]
bounds = []
start = 0
for c in clusters:
    n = int((labels == c).sum())
    bounds.append((start, start + n))
    start += n
starts = np.array([b[0] for b in bounds])

vocab_files = sorted((DATA / "vocab_store").glob("chunk_*.npy"))
n_tokens = sum(int(np.load(f, mmap_mode="r").shape[0]) for f in vocab_files)
print(f"{n_tokens} tokens")

# ---- Pass 1: global sums (thresholds), cluster sums and sums of squares.
global_sum = np.zeros(n_tokens, dtype=np.float64)
cluster_sum = np.zeros((len(clusters), n_tokens), dtype=np.float64)
cluster_sumsq = np.zeros((len(clusters), n_tokens), dtype=np.float64)
offset = 0
for f in vocab_files:
    W = np.load(f).astype(np.float32)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    m = W.shape[0]
    S = Xs @ W.T
    global_sum[offset : offset + m] = S.sum(axis=0)
    cluster_sum[:, offset : offset + m] = np.add.reduceat(S, starts, axis=0)
    cluster_sumsq[:, offset : offset + m] = np.add.reduceat(S * S, starts, axis=0)
    offset += m
    print(f"pass1 {f.name}", flush=True)
tau = global_sum / N  # per-token detection threshold

# ---- Pass 2: per-cluster counts above threshold.
cluster_cnt = np.zeros((len(clusters), n_tokens), dtype=np.float64)
offset = 0
for f in vocab_files:
    W = np.load(f).astype(np.float32)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    m = W.shape[0]
    S = Xs @ W.T
    above = (S > tau[offset : offset + m]).astype(np.float32)
    cluster_cnt[:, offset : offset + m] = np.add.reduceat(above, starts, axis=0)
    offset += m
    print(f"pass2 {f.name}", flush=True)

# ---- Statistics per cluster.
total_sumsq = cluster_sumsq.sum(axis=0)
total_cnt = cluster_cnt.sum(axis=0)
results: dict[int, list[dict]] = {}
all_rows = []
for i, c in enumerate(clusters):
    n_in = bounds[i][1] - bounds[i][0]
    n_out = N - n_in
    s_in = cluster_sum[i]
    mean_in = s_in / n_in
    mean_out = (global_sum - s_in) / n_out
    var_in = np.maximum(cluster_sumsq[i] / n_in - mean_in**2, 0.0)
    var_out = np.maximum((total_sumsq - cluster_sumsq[i]) / n_out - mean_out**2, 0.0)
    se = np.sqrt(var_in / n_in + var_out / n_out)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0, (mean_in - mean_out) / se, 0.0)
    p_val = 2 * stats.norm.sf(np.abs(t_stat))
    p_adj = np.minimum(1.0, p_val * n_tokens)
    log2fc = np.log2(np.maximum(mean_in, 1e-3) / np.maximum(mean_out, 1e-3))
    pct1 = cluster_cnt[i] / n_in
    pct2 = (total_cnt - cluster_cnt[i]) / n_out

    keep = (p_adj < MAX_PADJ) & (pct1 >= MIN_PCT) & (log2fc >= MIN_LOG2FC)
    idx = np.where(keep)[0]
    rows = []
    for j in idx:
        text = texts[j].strip()
        if not text:
            continue
        rows.append(
            {
                "cluster": c,
                "token_id": int(j),
                "token": text,
                "p_val": float(p_val[j]),
                "avg_log2FC": float(log2fc[j]),
                "pct1": float(pct1[j]),
                "pct2": float(pct2[j]),
                "p_val_adj": float(p_adj[j]),
            }
        )
    # Dedupe identical strings, keeping the strongest fold change.
    by_text: dict[str, dict] = {}
    for r in rows:
        cur = by_text.get(r["token"])
        if cur is None or r["avg_log2FC"] > cur["avg_log2FC"]:
            by_text[r["token"]] = r
    rows = sorted(by_text.values(), key=lambda r: -r["avg_log2FC"])
    results[c] = rows
    all_rows.extend(rows)
    print(f"cluster {c}: {len(rows)} markers", flush=True)

(DATA / "markers_vocab.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
with open(OUT / "markers_vocab.csv", "w", newline="") as f:
    w = csv.DictWriter(
        f, fieldnames=["cluster", "token", "p_val", "avg_log2FC", "pct1", "pct2", "p_val_adj"]
    )
    w.writeheader()
    for r in all_rows:
        w.writerow({k: r[k] for k in w.fieldnames})

sizes = {c: int((labels == c).sum()) for c in clusters}
lines = [
    "# 語彙マーカー（Seurat式：Welch t検定＋Bonferroni補正）",
    "",
    f"絞り込み: p_val_adj < {MAX_PADJ}, pct.1 >= {MIN_PCT}, avg_log2FC >= {MIN_LOG2FC}。"
    "検出閾値はトークンごとの全コーパス平均類似度。",
    "",
]
for c in clusters:
    lines.append(f"## クラスタ{c}（{sizes[c]}件）")
    for r in results[c][:15]:
        lines.append(
            f"- {r['token']} — log2FC {r['avg_log2FC']:.2f}, "
            f"pct.1 {r['pct1']:.2f} / pct.2 {r['pct2']:.2f}, p_adj {r['p_val_adj']:.1e}"
        )
    if not results[c]:
        lines.append("- （条件を満たすマーカーなし）")
    lines.append("")
(OUT / "markers_vocab.md").write_text("\n".join(lines))
print("wrote output/markers_vocab.md / .csv")
