"""Build cluster_labels_centered.json + ui_data_centered.json from
contrast_decode_centered.json. Same rules as apply_rescue_labels.py
(EN/JA script filter + label_stoplist.json, label = top-5 tokens,
catch-all when top sim < 0.05). Also writes ui_data_centered_space.json:
the Space copy with the extra per-token cleaning applied in previous
rounds (tokens that pass the character filter but are not EN/JA).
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

SPACE_EXTRA_STOP = {"讓人", "Yemek", "gratuitement", "洟", "琹", "佅",
                    "拍攝", "攝影", "體驗", "導演", "經濟", "音樂", "報導",
                    "军事", "員工", "時尚", "创意", "嫐", "毉", "Stati"}


def keep(tok):
    return bool(ALLOWED.match(tok)) and bool(HAS_WORD.search(tok))


def main():
    contrast = json.loads((DATA / "contrast_decode_centered.json").read_text())
    stoplist = set()
    sl = DATA / "label_stoplist.json"
    if sl.exists():
        stoplist = set(json.loads(sl.read_text()))
    labels_arr = np.load(DATA / "leiden_labels_centered.npy")
    X = np.load(DATA / "embeddings_centered.npy")
    points = [json.loads(l) for l in open(DATA / "points_centered.jsonl", encoding="utf-8")]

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
    (DATA / "cluster_labels_centered.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote cluster_labels_centered.json:", len(out), "clusters")

    noise = sum(1 for p in points if p["cluster"] < 0)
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
        },
        "labels": {k: {"label": v["label"], "terms": v["terms"], "size": v["size"]} for k, v in out.items()},
        "meta": {"total": len(points), "clusters": len(out), "noise": noise},
    }
    with open(DATA / "ui_data_centered.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"ui_data_centered.json: {len(points)} points, {len(out)} clusters, noise {noise}")

    space = json.loads(json.dumps(data))
    for k, v in space["labels"].items():
        terms = [t for t in v["terms"] if t not in SPACE_EXTRA_STOP]
        v["terms"] = terms
        if not v["label"].startswith("寄せ集め"):
            v["label"] = " ・ ".join(terms[:5])
    with open(DATA / "ui_data_centered_space.json", "w", encoding="utf-8") as f:
        json.dump(space, f, ensure_ascii=False)
    print("ui_data_centered_space.json written (extra space cleaning applied)")


if __name__ == "__main__":
    main()
