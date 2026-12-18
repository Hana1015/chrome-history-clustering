"""Embed the 298 YouTube videos that appear only in the 2026-12-06
Takeout watch history (data/takeout-20261206/) and append them to the
rescue corpus: writes data/embeddings_plus.npy (37,885 x 768),
data/emb_urls_plus.json, data/points_plus_base.jsonl (display base
points for cluster_plus.py), data/texts_plus.jsonl (the new records in
rescued shape). Also merges the new videos into
data/youtube_history.jsonl and appends them to
data/subtitle_targets.jsonl (atomic rewrite). Chunk-cached in
data/plus_patch_store/ so restarts resume.
"""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_texts import BATCH, CHUNK, MODEL, TOK, build_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
TAKEOUT = DATA / "takeout-20261206"
PATCH = DATA / "plus_patch_store"


def jst_dash(s: str) -> str:
    return s.replace("/", "-")


def main() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    entries = [json.loads(l) for l in open(TAKEOUT / "watch_history_parsed.jsonl", encoding="utf-8")]
    new_first = {}
    for l in open(TAKEOUT / "new_videos.jsonl", encoding="utf-8"):
        e = json.loads(l)
        new_first[e["video_id"]] = e
    watches = Counter()
    last_watch = {}
    meta = {}
    for e in entries:
        if e["video_id"] in new_first:
            watches[e["video_id"]] += 1
            if e["video_id"] not in last_watch or e["watched"] > last_watch[e["video_id"]]:
                last_watch[e["video_id"]] = e["watched"]
            meta[e["video_id"]] = e  # any entry carries title/channel

    urls_base = json.loads((DATA / "emb_urls_rescue.json").read_text())
    base_set = set(urls_base)
    X = np.load(DATA / "embeddings_rescue.npy").astype(np.float32)
    print(f"base matrix: {X.shape}", flush=True)

    recs, docs, new_points = [], [], []
    skipped = 0
    for vid in sorted(new_first):
        url = f"https://www.youtube.com/watch?v={vid}"
        if url in base_set:
            skipped += 1
            continue
        e = meta[vid]
        title = (e.get("title") or "").strip()
        channel = (e.get("channel") or "").strip()
        if not title:
            skipped += 1
            continue
        last = jst_dash(last_watch[vid])
        r = {
            "url": url,
            "domain": "www.youtube.com",
            "title": title,
            "page_title": title,
            "channel": channel,
            "text": " ".join(x for x in [title, channel] if x),
            "source": "youtube",
            "status": "metadata",
            "visits": watches[vid],
            "first": last,
            "last": last,
        }
        recs.append(r)
        docs.append({"url": url, "input": build_input(r, {})})
        new_points.append({
            "url": url, "title": title, "domain": "www.youtube.com",
            "visits": watches[vid], "last": last, "source": "youtube",
        })
    print(f"new docs to embed: {len(docs)} (skipped {skipped})", flush=True)

    with open(DATA / "texts_plus.jsonl", "w", encoding="utf-8") as f:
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

    plus_urls = urls_base + [d["url"] for d in docs]
    Xn = np.vstack([X] + [new_emb[d["url"]] for d in docs]).astype(np.float32) \
        if docs else X
    np.save(DATA / "embeddings_plus.npy", Xn)
    (DATA / "emb_urls_plus.json").write_text(json.dumps(plus_urls, ensure_ascii=False))
    print(f"wrote embeddings_plus.npy {Xn.shape}", flush=True)

    # display base points: rescue points without x/y/cluster + new points
    base_points = []
    for l in open(DATA / "points_rescue.jsonl", encoding="utf-8"):
        p = json.loads(l)
        base_points.append({k: p[k] for k in ("url", "title", "domain", "visits", "last", "source")})
    with open(DATA / "points_plus_base.jsonl", "w", encoding="utf-8") as f:
        for p in base_points + new_points:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"points_plus_base.jsonl: {len(base_points) + len(new_points)}", flush=True)

    # merge into youtube_history.jsonl (append only URLs not present)
    yh_path = DATA / "youtube_history.jsonl"
    existing_yh = set()
    for l in open(yh_path, encoding="utf-8"):
        existing_yh.add(json.loads(l)["url"])
    added_yh = 0
    with open(yh_path, "a", encoding="utf-8") as f:
        for r in recs:
            if r["url"] not in existing_yh:
                f.write(json.dumps({
                    "url": r["url"], "title": r["page_title"],
                    "channel": r["channel"], "watched_at": r["last"],
                    "watches": r["visits"],
                }, ensure_ascii=False) + "\n")
                added_yh += 1
    print(f"youtube_history.jsonl: +{added_yh}", flush=True)

    # append to subtitle targets (atomic rewrite)
    tgt_path = DATA / "subtitle_targets.jsonl"
    targets = [json.loads(l) for l in open(tgt_path, encoding="utf-8")]
    have = {t["video_id"] for t in targets}
    added_t = 0
    for r in recs:
        vid = r["url"].split("v=")[-1]
        if vid not in have:
            targets.append({"video_id": vid, "url": r["url"], "points": 1})
            added_t += 1
    tmp = tgt_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for t in targets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    tmp.replace(tgt_path)
    print(f"subtitle_targets.jsonl: +{added_t} -> {len(targets)}", flush=True)

    report = {"base_docs": len(urls_base), "added": len(docs), "skipped": skipped,
              "total_docs": len(plus_urls), "subtitle_targets_total": len(targets)}
    (OUT / "plus_embed_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("PLUS EMBED DONE", report, flush=True)


if __name__ == "__main__":
    main()
