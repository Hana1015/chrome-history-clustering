"""Apply neighbour-contrast decoding results as the cluster labels.

label = top-5 contrast tokens joined; terms = full top-15 list.
Cluster 6 is the catch-all with no direction in every method tried, so
its label says so (its token list is still kept in terms).
Preserves size/examples in data/cluster_labels.json, then the caller
re-runs prepare_ui_data.py.
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

contrast = json.loads((DATA / "contrast_decode.json").read_text())
labels = json.loads((DATA / "cluster_labels.json").read_text())

for cid, entry in labels.items():
    toks = [t["token"].strip() for t in contrast[cid]]
    toks = [t for t in toks if t]
    entry["terms"] = toks[:15]
    entry["label"] = "寄せ集め（方向なし）" if cid == "6" else " ・ ".join(toks[:5])

(DATA / "cluster_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1))
print("labels updated for", len(labels), "clusters")
for cid in ("0", "1", "2", "5", "6", "51", "71"):
    print(cid, "->", labels[cid]["label"])
