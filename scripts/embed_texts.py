#!/usr/bin/env python3
"""Embed fetched texts with EmbeddingGemma-2 (ONNX q4). Incremental and
resumable: chunks are keyed by URL in data/emb_store/, so this can run
while fetching is still in progress and be re-run later to embed only the
documents that are new since the previous run.

Input text per document: the model's "Clustering" prompt prefix plus
"<title> <body lead>", tokenized with truncation at 256 tokens.
Embeddings are 768-dim, L2-normalized.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "data" / "texts.jsonl"
STORE = ROOT / "data" / "emb_store"
MODEL = ROOT / "model2" / "onnx" / "model_q4.onnx"
TOK = ROOT / "model2" / "tokenizer.json"
PROMPT = "task: clustering | query: "
MAXLEN = 256
BATCH = 16
CHUNK = 512


def build_input(r: dict, yt_hist: dict) -> str:
    """Assemble every semantically useful field into the embedding input:
    page title, history title (when different), channel name, site/domain,
    and the body or description lead. Raw IDs are random strings with no
    similarity signal, so they are deliberately left out."""
    page_title = (r.get("page_title") or "").strip()
    hist_title = (r.get("title") or "").strip()
    titles = []
    for t in (page_title, hist_title):
        # Chrome-history YouTube titles carry a constant " - YouTube"
        # suffix that adds no similarity signal
        if t.endswith(" - YouTube"):
            t = t[: -len(" - YouTube")].strip()
        if t and t not in titles:
            titles.append(t)
    parts = []
    if titles:
        parts.append("title: " + " / ".join(titles))
    channel = (r.get("channel") or "").strip()
    if not channel and r["url"] in yt_hist:
        channel = (yt_hist[r["url"]].get("channel") or "").strip()
    if channel:
        parts.append("channel: " + channel)
    if r.get("domain"):
        parts.append("site: " + r["domain"])
    body = (r.get("text") or "").strip()
    # metadata-only YouTube records store "title channel" as their text,
    # which the fields above already carry
    if r.get("source") == "youtube" and r.get("status") == "metadata":
        body = ""
    if body:
        parts.append("text: " + body)
    return PROMPT + " | ".join(parts)


def load_done() -> set[str]:
    done = set()
    if STORE.exists():
        for f in STORE.glob("chunk_*.json"):
            done.update(json.load(open(f, encoding="utf-8")))
    return done


def main() -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    done = load_done()
    yt_hist = {}
    yh = ROOT / "data" / "youtube_history.jsonl"
    if yh.exists():
        for l in open(yh, encoding="utf-8"):
            e = json.loads(l)
            yt_hist[e["url"]] = e

    docs = []
    seen = set(done)
    skipped_url_only = 0
    for l in open(TEXTS, encoding="utf-8"):
        r = json.loads(l)
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        # Guard (2026-12-07): a record whose body is just its own URL is
        # a fetch-failure fallback with no content signal. Never embed
        # it; it belongs with the failed records, not in the corpus.
        if (r.get("text") or "").strip() == r["url"]:
            skipped_url_only += 1
            continue
        text = build_input(r, yt_hist)
        if len(text) <= len(PROMPT):
            continue
        docs.append({"url": r["url"], "input": text})
    print(f"already embedded: {len(done)}, new documents: {len(docs)}, "
          f"skipped url-only fallback records: {skipped_url_only}",
          flush=True)
    if not docs:
        print("EMBEDDING DONE (nothing new)", flush=True)
        return

    tok = Tokenizer.from_file(str(TOK))
    tok.enable_truncation(max_length=MAXLEN)
    encs = tok.encode_batch([d["input"] for d in docs])
    order = sorted(range(len(docs)), key=lambda i: len(encs[i].ids))
    del encs

    existing = sorted(STORE.glob("chunk_*.npy"))
    next_chunk = len(existing)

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
    done_docs = 0
    for ci in range(n_chunks):
        idxs = order[ci * CHUNK:(ci + 1) * CHUNK]
        embs = []
        for b in range(0, len(idxs), BATCH):
            bidx = idxs[b:b + BATCH]
            embs.append(embed_batch([docs[i]["input"] for i in bidx]))
        arr = np.concatenate(embs).astype(np.float32)
        gi = next_chunk + ci
        np.save(STORE / f"chunk_{gi:04d}.npy", arr)
        with open(STORE / f"chunk_{gi:04d}.json", "w", encoding="utf-8") as f:
            json.dump([docs[i]["url"] for i in idxs], f)
        done_docs += len(idxs)
        rate = done_docs / (time.time() - t0)
        print(f"chunk {ci + 1}/{n_chunks} total_new={done_docs}/{len(order)} "
              f"({rate:.2f} docs/s)", flush=True)
    print("EMBEDDING DONE", flush=True)


if __name__ == "__main__":
    main()
