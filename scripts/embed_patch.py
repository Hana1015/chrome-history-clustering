#!/usr/bin/env python3
"""Re-embed only the URLs whose record changed in the refetch merge and
patch their rows in the full embedding matrix.

Reads the URL order from data/emb_store (same assembly as cluster.py),
recomputes build_input for data/changed_urls.json from the merged
texts.jsonl, embeds them with the same ONNX setup as embed_texts.py
(per-512-chunk cache in data/patch_store/ so restarts resume), and
writes data/embeddings_full.npy + data/emb_urls.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_texts import BATCH, CHUNK, MODEL, TOK, build_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STORE = DATA / "emb_store"
PATCH = DATA / "patch_store"


def main() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    embs, urls = [], []
    for cf in sorted(STORE.glob("chunk_*.npy")):
        embs.append(np.load(cf))
        urls += json.load(open(cf.with_suffix(".json"), encoding="utf-8"))
    X = np.concatenate(embs)
    row_of = {u: i for i, u in enumerate(urls)}
    print(f"base matrix: {X.shape}", flush=True)

    changed = json.load(open(DATA / "changed_urls.json", encoding="utf-8"))
    excluded = set()
    ex_path = DATA / "excluded_urls.json"
    if ex_path.exists():
        excluded = set(json.load(open(ex_path, encoding="utf-8")))
    changed = [u for u in changed if u not in excluded]
    print(f"excluded (failed) urls: {len(excluded)}", flush=True)
    meta = {}
    for l in open(DATA / "texts.jsonl", encoding="utf-8"):
        r = json.loads(l)
        meta[r["url"]] = r
    yt_hist = {}
    yh = DATA / "youtube_history.jsonl"
    if yh.exists():
        for l in open(yh, encoding="utf-8"):
            e = json.loads(l)
            yt_hist[e["url"]] = e

    docs = []
    for u in changed:
        r = meta.get(u)
        if r is None:
            continue
        docs.append({"url": u, "input": build_input(r, yt_hist)})
    print(f"to re-embed: {len(docs)}", flush=True)

    PATCH.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(TOK))
    tok.enable_truncation(max_length=256)
    encs = tok.encode_batch([d["input"] for d in docs])
    order = sorted(range(len(docs)), key=lambda i: len(encs[i].ids))
    del encs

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

    n_chunks = (len(order) + CHUNK - 1) // CHUNK
    t0 = time.time()
    new_rows: dict[str, np.ndarray] = {}
    for ci in range(n_chunks):
        cache = PATCH / f"chunk_{ci:04d}.npy"
        idxs = order[ci * CHUNK:(ci + 1) * CHUNK]
        chunk_urls = [docs[i]["url"] for i in idxs]
        if cache.exists() and (PATCH / f"chunk_{ci:04d}.json").exists() \
                and json.load(open(PATCH / f"chunk_{ci:04d}.json",
                                   encoding="utf-8")) == chunk_urls:
            arr = np.load(cache)
        else:
            parts = []
            for b in range(0, len(idxs), BATCH):
                bidx = idxs[b:b + BATCH]
                parts.append(embed_batch([docs[i]["input"] for i in bidx]))
            arr = np.concatenate(parts).astype(np.float32)
            np.save(cache, arr)
            with open(PATCH / f"chunk_{ci:04d}.json", "w",
                      encoding="utf-8") as f:
                json.dump(chunk_urls, f)
        for j, u in enumerate(chunk_urls):
            new_rows[u] = arr[j]
        rate = (ci + 1) * CHUNK / max(time.time() - t0, 1)
        print(f"chunk {ci + 1}/{n_chunks} ({rate:.2f} docs/s)", flush=True)

    missing = []
    for u, vec in new_rows.items():
        if u in row_of:
            X[row_of[u]] = vec
        else:
            missing.append(u)
    if missing:
        extra = np.stack([new_rows[u] for u in missing])
        X = np.concatenate([X, extra])
        urls += missing
        print(f"appended {len(missing)} rows not in the original store",
              flush=True)
    if excluded:
        keep_mask = np.array([u not in excluded for u in urls])
        dropped = int((~keep_mask).sum())
        X = X[keep_mask]
        urls = [u for u, k in zip(urls, keep_mask) if k]
        print(f"dropped {dropped} failed rows; matrix now {X.shape}",
              flush=True)
    np.save(DATA / "embeddings_full.npy", X)
    with open(DATA / "emb_urls.json", "w", encoding="utf-8") as f:
        json.dump(urls, f)
    print(f"PATCH DONE matrix: {X.shape}", flush=True)


if __name__ == "__main__":
    main()
