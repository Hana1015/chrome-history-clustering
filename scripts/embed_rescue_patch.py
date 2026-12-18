"""Re-embed the rescued YouTube docs (title/channel recovered by
yt-dlp, see scripts/rescue_youtube.py) and write
data/embeddings_rescue.npy: the embeddings_v2 rows for every kept URL
(all except the unrecoverable fallback records), with rescued rows
replaced by fresh embeddings. Also writes data/emb_urls_rescue.json,
data/texts_rescued.jsonl and output/rescue_embed_report.json.
Chunk-cached in data/rescue_patch_store/ so restarts resume.
"""

import json
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_texts import BATCH, CHUNK, MODEL, TOK, build_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
PATCH = DATA / "rescue_patch_store"


def best_results() -> dict:
    """url -> best rescue result (ok wins, then dead, then latest)."""
    best = {}
    for l in open(OUT / "rescue_results.jsonl", encoding="utf-8"):
        r = json.loads(l)
        prev = best.get(r["url"])
        if prev is None:
            best[r["url"]] = r
        elif r["status"] == "ok":
            best[r["url"]] = r
        elif prev["status"] not in ("ok", "dead"):
            best[r["url"]] = r
    return best


def main() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    X = np.load(DATA / "embeddings_v2.npy").astype(np.float32)
    urls = json.loads((DATA / "emb_urls.json").read_text())
    row_of = {u: i for i, u in enumerate(urls)}
    print(f"base matrix: {X.shape}", flush=True)

    base_meta = {}
    targets = set()
    for line in open(DATA / "texts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        base_meta[r["url"]] = r
        if r.get("text") == r.get("url") and r.get("status") == "metadata":
            targets.add(r["url"])

    results = best_results()
    rescued, excluded = [], []
    for u in sorted(targets):
        res = results.get(u)
        if res and res["status"] == "ok" and (res.get("title") or "").strip():
            rescued.append(u)
        else:
            excluded.append(u)
    print(f"targets {len(targets)}: rescued {len(rescued)}, excluded {len(excluded)}", flush=True)

    # Rebuild records in the successful-metadata shape
    # (fetch_youtube_oembed.py): text = "title channel",
    # page_title = title; build_input zeroes the body for
    # source=youtube/status=metadata and uses title/channel/site.
    docs = []
    recs = []
    for u in rescued:
        res = results[u]
        base = base_meta.get(u, {})
        hist = (base.get("title") or "").strip()
        if hist == u or hist.startswith("https://"):
            hist = ""
        title = res["title"].strip()
        channel = (res.get("channel") or "").strip()
        r = {
            "url": u,
            "domain": base.get("domain") or "www.youtube.com",
            "title": hist,
            "page_title": title,
            "channel": channel,
            "text": " ".join(x for x in [title, channel] if x),
            "source": "youtube",
            "status": "metadata",
            "visits": base.get("visits", 1),
            "first": base.get("first", ""),
            "last": base.get("last", ""),
        }
        recs.append(r)
        docs.append({"url": u, "input": build_input(r, {})})
    with open(DATA / "texts_rescued.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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

    new_emb = {}
    n_chunks = (len(order) + CHUNK - 1) // CHUNK if order else 0
    t0 = time.time()
    for ci in range(n_chunks):
        cache = PATCH / f"chunk_{ci:04d}.npy"
        idxs = order[ci * CHUNK:(ci + 1) * CHUNK]
        chunk_urls = [docs[i]["url"] for i in idxs]
        meta_f = PATCH / f"chunk_{ci:04d}.json"
        if cache.exists() and meta_f.exists() and json.loads(meta_f.read_text()) == chunk_urls:
            arr = np.load(cache)
        else:
            parts = []
            for b in range(0, len(idxs), BATCH):
                bidx = idxs[b:b + BATCH]
                parts.append(embed_batch([docs[i]["input"] for i in bidx]))
            arr = np.concatenate(parts).astype(np.float32)
            np.save(cache, arr)
            meta_f.write_text(json.dumps(chunk_urls))
        for j, u in enumerate(chunk_urls):
            new_emb[u] = arr[j]
        print(f"chunk {ci + 1}/{n_chunks} ({(ci + 1) * CHUNK / max(time.time() - t0, 1):.2f} docs/s)", flush=True)

    excluded_set = set(excluded)
    kept_urls = [u for u in urls if u not in excluded_set]
    rows = []
    for u in kept_urls:
        rows.append(new_emb[u] if u in new_emb else X[row_of[u]])
    Xn = np.stack(rows).astype(np.float32)
    np.save(DATA / "embeddings_rescue.npy", Xn)
    (DATA / "emb_urls_rescue.json").write_text(json.dumps(kept_urls, ensure_ascii=False))
    report = {"base_docs": len(urls), "targets": len(targets),
              "rescued": len(rescued), "excluded": len(excluded),
              "kept_docs": len(kept_urls)}
    (OUT / "rescue_embed_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("wrote embeddings_rescue.npy", report, flush=True)


if __name__ == "__main__":
    main()
