"""Decode every vocabulary token id in data/vocab_store to its string.

Output: data/vocab_texts.json — list of strings aligned with the row order
of the concatenated vocab_store chunks (chunk_0000, chunk_0001, ...).
Also writes data/doc_meta.jsonl (title/url per document, aligned with
data/embeddings_full.npy rows) from data/ui_data.json.
"""

import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

tok = Tokenizer.from_file(str(ROOT / "model2" / "tokenizer.json"))

ids: list[int] = []
store = sorted((DATA / "vocab_store").glob("chunk_*.json"))
for path in store:
    ids.extend(json.loads(path.read_text()))
print(f"{len(ids)} token ids")

texts: list[str] = []
B = 8192
for i in range(0, len(ids), B):
    texts.extend(tok.decode([tid]) for tid in ids[i : i + B])
    print(f"  decoded {min(i + B, len(ids))}/{len(ids)}", flush=True)
(DATA / "vocab_texts.json").write_text(json.dumps(texts, ensure_ascii=False))
print("wrote data/vocab_texts.json")

ui = json.loads((DATA / "ui_data.json").read_text())
pts = ui["points"]
with open(DATA / "doc_meta.jsonl", "w") as f:
    for t, u in zip(pts["t"], pts["u"]):
        f.write(json.dumps({"title": t, "url": u}, ensure_ascii=False) + "\n")
print("wrote data/doc_meta.jsonl")
