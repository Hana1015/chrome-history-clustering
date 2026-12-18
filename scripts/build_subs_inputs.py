#!/usr/bin/env python3
"""Build the re-embedding inputs for the subtitle integration,
with same-video deduplication (user instruction, 2026-12-09).

Corpus definition for the *_subs build:
- Non-YouTube rows (and YouTube rows without a video_id): all kept.
- YouTube rows with a video_id: only the FIRST row per video_id in
  emb_urls_plus.json order is kept; later duplicates are dropped
  from the subs corpus.

For every kept row whose video has fetched subtitles (status "ok" in
data/subtitles_index.jsonl), build the embedding input exactly the
way scripts/embed_texts.py does, except that the record's text is
replaced by the subtitle text, so the subtitle lands in the "text:"
field. Title / channel / site fields are unchanged.

Writes:
- data/emb_urls_subs.json       URLs of the new corpus, in order
- data/subs_kept_rows.json       original row index per new-corpus row
- data/subs_inputs.jsonl         {"row", "new_row", "url", "video_id", "input"}
                                 for kept rows to re-embed (row = original index)
- data/subs_changed_rows.json    sorted original row indices to re-embed
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from embed_texts import build_input  # noqa: E402

VID_PATTERNS = [
    re.compile(r"[?&]v=([\w-]{11})"),
    re.compile(r"/shorts/([\w-]{11})"),
    re.compile(r"/live/([\w-]{11})"),
    re.compile(r"youtu\.be/([\w-]{11})"),
]


def video_id(url: str):
    for p in VID_PATTERNS:
        m = p.search(url)
        if m:
            return m.group(1)
    return None


def main() -> None:
    urls = json.loads((DATA / "emb_urls_plus.json").read_text())

    records = {}
    for fn in ("texts.jsonl", "texts_plus.jsonl"):
        for l in open(DATA / fn, encoding="utf-8"):
            r = json.loads(l)
            records[r["url"]] = r

    yt_hist = {}
    yh = DATA / "youtube_history.jsonl"
    if yh.exists():
        for l in open(yh, encoding="utf-8"):
            e = json.loads(l)
            yt_hist[e["url"]] = e

    status = {}
    for l in open(DATA / "subtitles_index.jsonl", encoding="utf-8"):
        d = json.loads(l)
        status[d["video_id"]] = d["status"]

    # --- deduplication pass: first row per video_id wins ---
    seen_vids: dict[str, int] = {}
    kept_rows: list[int] = []
    row_vid: dict[int, str] = {}
    dropped = 0
    for i, u in enumerate(urls):
        vid = video_id(u)
        if vid is not None:
            row_vid[i] = vid
            if vid in seen_vids:
                dropped += 1
                continue
            seen_vids[vid] = i
        kept_rows.append(i)
    new_row_of = {orig: j for j, orig in enumerate(kept_rows)}
    print(f"corpus rows: {len(urls)} -> kept {len(kept_rows)}, dropped duplicates {dropped}")
    print(f"unique video_ids: {len(seen_vids)}")

    (DATA / "emb_urls_subs.json").write_text(
        json.dumps([urls[i] for i in kept_rows], ensure_ascii=False))
    (DATA / "subs_kept_rows.json").write_text(json.dumps(kept_rows))

    sub_cache: dict[str, str] = {}

    def subtitle(vid: str) -> str:
        if vid not in sub_cache:
            p = DATA / "subtitles" / f"{vid}.txt"
            sub_cache[vid] = p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else ""
        return sub_cache[vid]

    out = []
    counts = {"ok": 0, "no_subs": 0, "dead": 0, "no_videoid": 0,
              "not_in_index": 0, "no_record": 0, "empty_subtitle": 0}
    for i in kept_rows:
        u = urls[i]
        vid = row_vid.get(i)
        if vid is None:
            counts["no_videoid"] += 1
            continue
        st = status.get(vid)
        if st is None:
            counts["not_in_index"] += 1
            continue
        counts[st] += 1
        if st != "ok":
            continue
        r = records.get(u)
        if r is None:
            counts["no_record"] += 1
            continue
        sub = subtitle(vid)
        if not sub:
            counts["empty_subtitle"] += 1
            continue
        r2 = dict(r)
        r2["text"] = sub
        if r2.get("status") == "metadata":
            # build_input drops the body of metadata-only YouTube
            # records; the subtitle must reach the text: field.
            r2["status"] = "subtitles"
        text = build_input(r2, yt_hist)
        out.append({"row": i, "new_row": new_row_of[i], "url": u,
                    "video_id": vid, "input": text})

    with open(DATA / "subs_inputs.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    rows = sorted(o["row"] for o in out)
    (DATA / "subs_changed_rows.json").write_text(json.dumps(rows))
    print(f"kept-row counts by subtitle status: {counts}")
    print(f"re-embed inputs: {len(out)} (unique videos: {len({o['video_id'] for o in out})})")


if __name__ == "__main__":
    main()
