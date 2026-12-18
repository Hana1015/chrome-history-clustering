"""Labels + UI data for the subset re-clustering (plus-overall based).
Mirror of labels_subset_new.py: neighbour-contrast decoding on the
subset clusters, EN/JA script filter + label_stoplist.json
(case-insensitive), label = top-5 tokens, terms up to 15.
Writes data/contrast_decode_subset_centered.json,
data/cluster_labels_subset_centered.json, data/ui_data_subset_centered.json
and data/ui_data_subset_centered_space.json (Space copy with the extra
per-token cleaning applied in previous rounds).
"""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
K_NEIGHBORS = 3
TOP_N = 25

ALLOWED = re.compile(
    r"^[A-Za-z0-9\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A"
    r"'\-\.\u30FB]+$"
)
HAS_WORD = re.compile(
    r"[A-Za-z\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF21-\uFF3A\uFF41-\uFF5A]"
)

SPACE_EXTRA_STOP = {"拍攝", "攝影", "體驗", "導演", "經濟", "音樂", "報導",
                    "军事", "員工", "時尚", "创意", "嫐", "毉", "Stati", "洟", "佅",
                    "讓人", "Yemek", "gratuitement", "琹"}


def keep(tok):
    return bool(ALLOWED.match(tok)) and bool(HAS_WORD.search(tok))


def main():
    X = np.load(DATA / "embeddings_centered.npy")
    rows = np.array(json.loads((DATA / "subset_rows_centered.json").read_text()))
    labels = np.load(DATA / "leiden_labels_subset_centered.npy")
    Xs = X[rows]
    texts = json.loads((DATA / "vocab_texts.json").read_text())
    clusters = sorted(set(labels.tolist()))
    print(f"{len(Xs)} docs, {len(clusters)} clusters", flush=True)

    centroids = {c: Xs[labels == c].mean(axis=0) for c in clusters}
    C = np.stack([centroids[c] for c in clusters])
    Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
    sim = Cn @ Cn.T
    np.fill_diagonal(sim, -np.inf)
    directions = {}
    for i, c in enumerate(clusters):
        nn = np.argsort(-sim[i])[:K_NEIGHBORS]
        contrast = C[i] - C[nn].mean(axis=0)
        directions[c] = contrast / np.linalg.norm(contrast)

    D = np.stack([directions[c] for c in clusters])
    best = {c: [] for c in clusters}
    for npy in sorted((DATA / "vocab_store").glob("chunk_*.npy")):
        W = np.load(npy).astype(np.float32)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        S = D @ W.T
        offset = int(npy.stem.split("_")[1]) * W.shape[0]
        for i, c in enumerate(clusters):
            top = np.argsort(-S[i])[:TOP_N]
            for j in top:
                best[c].append((float(S[i, j]), texts[offset + int(j)]))
    contrast = {}
    for c in clusters:
        seen = {}
        for score, text in sorted(best[c], key=lambda p: -p[0]):
            t = text.strip()
            if t and (t not in seen or score > seen[t]):
                seen[t] = score
        ranked = sorted(seen.items(), key=lambda p: -p[1])[:TOP_N]
        contrast[str(c)] = [{"token": t, "sim": round(s, 4)} for t, s in ranked]
    (DATA / "contrast_decode_subset_centered.json").write_text(json.dumps(contrast, ensure_ascii=False, indent=1))
    print("wrote contrast_decode_subset_centered.json", flush=True)

    stoplist = {s.lower() for s in json.loads((DATA / "label_stoplist.json").read_text())}
    points = [json.loads(l) for l in open(DATA / "points_subset_centered.jsonl", encoding="utf-8")]
    out = {}
    for cid, toks in contrast.items():
        c = int(cid)
        raw = [t["token"].strip() for t in toks]
        kept = [t for t in raw if t and keep(t) and t.lower() not in stoplist]
        idx = np.where(labels == c)[0]
        centroid = Xs[idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        sims = Xs[idx] @ centroid
        top_local = idx[np.argsort(-sims)[:5]]
        examples = [points[i]["title"] for i in top_local]
        top_sim = toks[0]["sim"] if toks else 0.0
        out[cid] = {
            "label": "寄せ集め（方向なし）" if top_sim < 0.05 else " ・ ".join(kept[:5]),
            "terms": kept[:15],
            "size": int(len(idx)),
            "examples": examples,
        }
        print(cid, "top_sim", top_sim, "->", out[cid]["label"])
    (DATA / "cluster_labels_subset_centered.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    data = {
        "points": {
            "x": [round(p["x"], 2) for p in points],
            "y": [round(p["y"], 2) for p in points],
            "c": [p["cluster"] for p in points],
            "t": [p["title"] for p in points],
            "u": [p["url"] for p in points],
            "d": [p["domain"] for p in points],
            "v": [p["visits"] for p in points],
            "l": [p["last"] for p in points],
            "o": [p["orig_cluster"] for p in points],
        },
        "labels": {k: {"label": v["label"], "terms": v["terms"], "size": v["size"]} for k, v in out.items()},
        "meta": {"total": len(points), "clusters": len(out), "noise": 0},
    }
    with open(DATA / "ui_data_subset_centered.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"ui_data_subset_centered.json: {len(points)} points, {len(out)} clusters")

    space = json.loads(json.dumps(data))
    for k, v in space["labels"].items():
        terms = [t for t in v["terms"] if t not in SPACE_EXTRA_STOP]
        v["terms"] = terms
        if not v["label"].startswith("寄せ集め"):
            v["label"] = " ・ ".join(terms[:5])
    with open(DATA / "ui_data_subset_centered_space.json", "w", encoding="utf-8") as f:
        json.dump(space, f, ensure_ascii=False)
    print("ui_data_subset_centered_space.json written (extra space cleaning applied)")


if __name__ == "__main__":
    main()
