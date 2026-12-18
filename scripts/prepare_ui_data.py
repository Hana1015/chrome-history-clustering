#!/usr/bin/env python3
"""Build data/ui_data.json for the interactive Space from the final
points.jsonl + cluster_labels.json: columnar points {x, y (2 decimals),
c, t, u, d, v, l} + labels + meta.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

points = [json.loads(l) for l in open(DATA / "points.jsonl", encoding="utf-8")]
labels = json.load(open(DATA / "cluster_labels.json", encoding="utf-8"))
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
    "labels": {k: {"label": v["label"], "terms": v["terms"],
                   "size": v["size"]} for k, v in labels.items()},
    "meta": {"total": len(points), "clusters": len(labels), "noise": noise},
}
with open(DATA / "ui_data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"ui_data.json: {len(points)} points, {len(labels)} clusters, "
      f"noise {noise}")
