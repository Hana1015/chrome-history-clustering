#!/usr/bin/env python3
"""Parse the Google Takeout YouTube export and merge new videos into
data/targets.jsonl.

Sources: watch-history.html (watched videos with title/channel/time) and
the playlist CSVs (saved videos). Videos already in targets.jsonl are
skipped. Watch metadata is kept in data/youtube_history.jsonl.
The fetcher is resumable, so appended targets are picked up by the next
fetch run.
"""
import csv
import glob
import html as htmllib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TAKEOUT = DATA / "takeout"


def vid_url(raw: str) -> str | None:
    try:
        qs = parse_qs(urlsplit(raw).query)
    except ValueError:
        return None
    v = qs.get("v", [None])[0]
    if v and re.fullmatch(r"[A-Za-z0-9_-]{11}", v):
        return f"https://www.youtube.com/watch?v={v}"
    return None


def parse_watch_history() -> list[dict]:
    path = next(TAKEOUT.rglob("watch-history.html"))
    doc = path.read_text(encoding="utf-8", errors="replace")
    # Each entry: a content-cell div with the video link, then optionally a
    # channel link, then a date line like "Dec 2, 2026, 10:15:22 AM JST"
    entries = []
    cell_re = re.compile(
        r'<a href="(https://www\.youtube\.com/watch\?v=[^"]+)">(.*?)</a>'
        r'(.*?)</div>', re.S)
    date_re = re.compile(
        r'([A-Z][a-z]{2} \d{1,2}, \d{4}, \d{1,2}:\d{2}:\d{2} [AP]M [A-Z]+)')
    chan_re = re.compile(r'<a href="https://www\.youtube\.com/(?:channel|@)[^"]*">'
                         r'(.*?)</a>', re.S)
    for m in cell_re.finditer(doc):
        url = vid_url(htmllib.unescape(m.group(1)))
        if not url:
            continue
        title = re.sub(r"<[^>]+>", "", m.group(2))
        rest = m.group(3)
        cm = chan_re.search(rest)
        dm = date_re.search(rest)
        entries.append({
            "url": url,
            "title": htmllib.unescape(title).strip(),
            "channel": htmllib.unescape(
                re.sub(r"<[^>]+>", "", cm.group(1))).strip() if cm else "",
            "watched_at": dm.group(1) if dm else "",
        })
    return entries


def parse_playlists() -> list[dict]:
    out = []
    for path in TAKEOUT.rglob("*.csv"):
        try:
            with open(path, encoding="utf-8", errors="replace",
                      newline="") as f:
                rows = list(csv.reader(f))
        except Exception:
            continue
        if not rows or "動画 ID" not in (rows[0][0] if rows[0] else ""):
            continue  # subscriptions / playlist-metadata CSVs are not videos
        for row in rows[1:]:
            if row and re.fullmatch(r"[A-Za-z0-9_-]{11}", row[0].strip()):
                out.append({
                    "url": f"https://www.youtube.com/watch?v={row[0].strip()}",
                    "title": "", "channel": "",
                    "watched_at": row[1] if len(row) > 1 else "",
                })
    return out


def main() -> None:
    watched = parse_watch_history()
    saved = parse_playlists()
    print(f"watch-history entries: {len(watched)}")
    print(f"playlist video refs: {len(saved)}")

    # aggregate per video URL
    agg: dict[str, dict] = {}
    for e in watched + saved:
        a = agg.get(e["url"])
        if a is None:
            a = agg[e["url"]] = {**e, "watches": 0}
        a["watches"] += 1
        if e["title"] and not a["title"]:
            a["title"] = e["title"]
        if e["channel"] and not a["channel"]:
            a["channel"] = e["channel"]
        if e["watched_at"] and e["watched_at"] > a["watched_at"]:
            a["watched_at"] = e["watched_at"]
    print(f"unique videos in takeout: {len(agg)}")

    with open(DATA / "youtube_history.jsonl", "w", encoding="utf-8") as f:
        for a in agg.values():
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    existing = set()
    for l in open(DATA / "targets.jsonl", encoding="utf-8"):
        existing.add(json.loads(l)["url"])
    in_history = set()
    for l in open(DATA / "urls.jsonl", encoding="utf-8"):
        in_history.add(json.loads(l)["url"])

    new = [a for u, a in agg.items() if u not in existing]
    already = len(agg) - len(new)
    print(f"already targeted: {already}, new to add: {len(new)} "
          f"(of which not in Chrome history at all: "
          f"{sum(1 for a in new if a['url'] not in in_history)})")

    with open(DATA / "targets.jsonl", "a", encoding="utf-8") as f:
        for a in new:
            f.write(json.dumps({
                "url": a["url"], "domain": "www.youtube.com",
                "title": a["title"], "visits": a["watches"],
                "first": a["watched_at"], "last": a["watched_at"],
            }, ensure_ascii=False) + "\n")
    print("appended to targets.jsonl")


if __name__ == "__main__":
    main()
