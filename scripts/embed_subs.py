#!/usr/bin/env python3
"""Re-embed the subtitle-bearing unique YouTube rows and assemble
data/embeddings_subs.npy: the DEDUPLICATED corpus matrix.

Rows are the kept rows of data/subs_kept_rows.json (first row per
video_id, all non-video rows), in that order; row order matches
data/emb_urls_subs.json. Kept rows without new subtitles copy their
vector from data/embeddings_plus.npy; kept rows with subtitles get
the freshly embedded subtitle-aware vector.

Reuse: chunks computed by the earlier (pre-dedup) run live in
data/subs_store/ with meta = original corpus row indices, so any
needed row already computed there is reused as-is. Missing rows are
embedded here and cached in data/subs_store_unique/ (chunk = 512 in
character-length order, meta = original row indices), so restarts
resume. Inputs are pre-truncated to 2,500 chars before tokenization:
the model truncates at 256 tokens anyway, and the first 256 tokens
are fully determined well inside that prefix, so results are
unchanged (this also keeps tokenization memory bounded -- the
all-at-once tokenizer pass OOM-killed this VM).

Production files are never modified.
"""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OLD_STORE = DATA / "subs_store"
STORE = DATA / "subs_store_unique"
MODEL = ROOT / "model2" / "onnx" / "model_q4.onnx"
TOK = ROOT / "model2" / "tokenizer.json"
MAXLEN = 256
BATCH = 16
CHUNK = 512
CHAR_CAP = 2500


def load_store(store: Path, into: dict) -> int:
    n = 0
    if not store.exists():
        return 0
    for meta_f in sorted(store.glob("chunk_*.json")):
        npy = meta_f.with_suffix(".npy")
        if not npy.exists():
            continue
        rows = json.loads(meta_f.read_text())
        arr = np.load(npy)
        if len(rows) != len(arr):
            continue
        for j, r in enumerate(rows):
            into[int(r)] = arr[j]
            n += 1
    return n


def main() -> None:
    items = [json.loads(l) for l in open(DATA / "subs_inputs.jsonl", encoding="utf-8")]
    kept_rows = json.loads((DATA / "subs_kept_rows.json").read_text())
    print(f"inputs to embed: {len(items)}, kept corpus rows: {len(kept_rows)}", flush=True)

    have: dict[int, np.ndarray] = {}
    n_old = load_store(OLD_STORE, have)
    n_uniq = load_store(STORE, have)
    print(f"reused vectors: {n_old} (pre-dedup store) + {n_uniq} (unique store)", flush=True)

    missing = [it for it in items if it["row"] not in have]
    print(f"rows still to embed: {len(missing)}", flush=True)

    if missing:
        inputs = [it["input"][:CHAR_CAP] for it in missing]
        mrows = [it["row"] for it in missing]
        order = sorted(range(len(missing)), key=lambda i: len(inputs[i]))

        STORE.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer.from_file(str(TOK))
        tok.enable_truncation(max_length=MAXLEN)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"],
                                    sess_options=so)
        empty = np.zeros((0, 512), dtype=np.float32)

        def embed_batch(texts: list[str]) -> np.ndarray:
            enc = tok.encode_batch(texts)
            maxlen = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), maxlen), dtype=np.int64)
            mask = np.zeros((len(enc), maxlen), dtype=np.int64)
            for i, e in enumerate(enc):
                ids[i, :len(e.ids)] = e.ids
                mask[i, :len(e.attention_mask)] = e.attention_mask
            out = sess.run(["sentence_embedding"],
                           {"input_ids": ids, "attention_mask": mask,
                            "image_features": empty, "video_features": empty,
                            "audio_features": empty})[0]
            return out / np.linalg.norm(out, axis=1, keepdims=True)

        existing = sorted(STORE.glob("chunk_*.npy"))
        next_chunk = len(existing)
        n_chunks = (len(order) + CHUNK - 1) // CHUNK
        t0 = time.time()
        for ci in range(n_chunks):
            idxs = order[ci * CHUNK:(ci + 1) * CHUNK]
            chunk_rows = [mrows[i] for i in idxs]
            parts = []
            for b in range(0, len(idxs), BATCH):
                bidx = idxs[b:b + BATCH]
                parts.append(embed_batch([inputs[i] for i in bidx]))
            arr = np.concatenate(parts).astype(np.float32)
            gi = next_chunk + ci
            np.save(STORE / f"chunk_{gi:04d}.npy", arr)
            (STORE / f"chunk_{gi:04d}.json").write_text(json.dumps(chunk_rows))
            for j, i in enumerate(idxs):
                have[mrows[i]] = arr[j]
            rate = (ci + 1) * CHUNK / max(time.time() - t0, 1)
            print(f"chunk {ci + 1}/{n_chunks}: embedded ({rate:.2f} docs/s overall)", flush=True)

    # --- assemble the deduplicated matrix ---
    Xp = np.load(DATA / "embeddings_plus.npy").astype(np.float32)
    kept = np.array(kept_rows)
    X = Xp[kept].copy()
    pos_of_row = {int(r): j for j, r in enumerate(kept_rows)}
    n_replaced = 0
    for it in items:
        r = it["row"]
        assert r in have, f"missing embedding for row {r}"
        X[pos_of_row[r]] = have[r]
        n_replaced += 1
    np.save(DATA / "embeddings_subs.npy", X)
    norms = np.linalg.norm(X, axis=1)
    print(f"wrote embeddings_subs.npy: {X.shape} (replaced {n_replaced} rows)")
    print(f"row norms: min {norms.min():.4f} max {norms.max():.4f}")


if __name__ == "__main__":
    main()
