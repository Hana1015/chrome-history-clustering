"""Build v3 cluster_labels.json from contrast_decode_v3.json.

- EN/JA script filter (same rule as filter_labels_en_ja.py) plus an
  optional data/label_stoplist.json (Latin-script foreign words etc.)
- label = top-5 filtered tokens; terms = up to 15
- a cluster whose top contrast similarity is < 0.05 has no clear
  direction -> label is 寄せ集め（方向なし）
- size from leiden_labels_v2; examples = titles of the 5 docs closest
  to the centroid (from points_v2.jsonl)
"""

import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

ALLOWED = re.compile(
    r"^[A-Za-z0-9\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A"
    r"'\-\.\u30FB]+$"
)
HAS_WORD = re.compile(
    r"[A-Za-z\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF21-\uFF3A\uFF41-\uFF5A]"
)


def keep(tok):
    return bool(ALLOWED.match(tok)) and bool(HAS_WORD.search(tok))


def main():
    contrast = json.loads((DATA / "contrast_decode_v3.json").read_text())
    stoplist = set()
    sl = DATA / "label_stoplist.json"
    if sl.exists():
        stoplist = set(json.loads(sl.read_text()))
    labels_arr = np.load(DATA / "leiden_labels_v2.npy")
    X = np.load(DATA / "embeddings_v2.npy")
    points = [json.loads(l) for l in open(DATA / "points_v2.jsonl", encoding="utf-8")]

    out = {}
    for cid, toks in contrast.items():
        c = int(cid)
        raw = [t["token"].strip() for t in toks]
        kept = [t for t in raw if t and keep(t) and t not in stoplist]
        idx = np.where(labels_arr == c)[0]
        centroid = X[idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        sims = X[idx] @ centroid
        top_local = idx[np.argsort(-sims)[:5]]
        examples = [points[i]["title"] for i in top_local]
        top_sim = toks[0]["sim"] if toks else 0.0
        out[cid] = {
            "label": "寄せ集め（方向なし）" if top_sim < 0.05 else " ・ ".join(kept[:5]),
            "terms": kept[:15],
            "size": int(len(idx)),
            "examples": examples,
        }
        print(cid, "top_sim", top_sim, "->", out[cid]["label"], f"({len(kept)} tokens)")
    (DATA / "cluster_labels.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote cluster_labels.json:", len(out), "clusters")


if __name__ == "__main__":
    main()
