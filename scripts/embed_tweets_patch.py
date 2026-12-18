"""Re-embed the x.com status docs with their fxtwitter contents and
write data/embeddings_v2.npy (embeddings_full.npy with those rows
replaced). Chunk-cached in data/tweet_patch_store/ so restarts resume.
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
PATCH = DATA / "tweet_patch_store"


def main() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    X = np.load(DATA / "embeddings_full.npy").astype(np.float32)
    urls = json.loads((DATA / "emb_urls.json").read_text())
    row_of = {u: i for i, u in enumerate(urls)}
    print(f"base matrix: {X.shape}", flush=True)

    meta = {}
    for line in open(DATA / "texts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        meta[r["url"]] = r

    docs = []
    for line in open(DATA / "tweet_texts.jsonl", encoding="utf-8"):
        t = json.loads(line)
        if "error" in t or not (t.get("text") or "").strip():
            continue
        u = t["url"]
        base = meta.get(u, {})
        text = t["text"].strip()
        if (t.get("quote_text") or "").strip():
            text += "\n" + t["quote_text"].strip()
        r = {
            "url": u,
            "title": base.get("title") or "",
            "page_title": "",
            "channel": t.get("name") or "",
            "domain": "x.com",
            "text": text,
        }
        docs.append({"url": u, "input": build_input(r, {})})
    print(f"to re-embed: {len(docs)}", flush=True)

    PATCH.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(TOK))
    tok.enable_truncation(max_length=256)
    encs = tok.encode_batch([d["input"] for d in docs])
    order = sorted(range(len(docs)), key=lambda i: len(encs[i].ids))
    del encs

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"], sess_options=so)
    empty = np.zeros((0, 512), dtype=np.float32)

    def embed_batch(texts):
        enc = tok.encode_batch(texts)
        maxlen = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), maxlen), dtype=np.int64)
        mask = np.zeros((len(enc), maxlen), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.attention_mask)] = e.attention_mask
        out = sess.run(
            ["sentence_embedding"],
            {"input_ids": ids, "attention_mask": mask,
             "image_features": empty, "video_features": empty, "audio_features": empty},
        )[0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    n_chunks = (len(order) + CHUNK - 1) // CHUNK
    t0 = time.time()
    patched = 0
    for ci in range(n_chunks):
        cache = PATCH / f"chunk_{ci:04d}.npy"
        idxs = order[ci * CHUNK : (ci + 1) * CHUNK]
        chunk_urls = [docs[i]["url"] for i in idxs]
        meta_f = PATCH / f"chunk_{ci:04d}.json"
        if cache.exists() and meta_f.exists() and json.loads(meta_f.read_text()) == chunk_urls:
            arr = np.load(cache)
        else:
            parts = []
            for b in range(0, len(idxs), BATCH):
                bidx = idxs[b : b + BATCH]
                parts.append(embed_batch([docs[i]["input"] for i in bidx]))
            arr = np.concatenate(parts).astype(np.float32)
            np.save(cache, arr)
            meta_f.write_text(json.dumps(chunk_urls))
        for j, u in enumerate(chunk_urls):
            if u in row_of:
                X[row_of[u]] = arr[j]
                patched += 1
        print(f"chunk {ci + 1}/{n_chunks} ({(ci + 1) * CHUNK / max(time.time() - t0, 1):.2f} docs/s)", flush=True)

    np.save(DATA / "embeddings_v2.npy", X)
    print(f"wrote embeddings_v2.npy, patched rows: {patched}", flush=True)


if __name__ == "__main__":
    main()
