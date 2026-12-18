#!/usr/bin/env python3
"""Pass 2: fetch YouTube targets added from Takeout via the oEmbed API.

The watch-history metadata (title/channel) is already known, and oEmbed
confirms title + author cheaply; descriptions are skipped for these
app-watched videos. Writes the same record shape as fetch_texts.py into
data/texts.jsonl. Resumable: URLs already in texts.jsonl are skipped.
Run after the main fetch pass finishes.
"""
import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/120.0 Safari/537.36")


async def main() -> None:
    yt_hist = {}
    for l in open(DATA / "youtube_history.jsonl", encoding="utf-8"):
        e = json.loads(l)
        yt_hist[e["url"]] = e

    done = set()
    for l in open(DATA / "texts.jsonl", encoding="utf-8"):
        try:
            done.add(json.loads(l)["url"])
        except Exception:
            pass

    todo = []
    for l in open(DATA / "targets.jsonl", encoding="utf-8"):
        t = json.loads(l)
        if t["domain"] == "www.youtube.com" and t["url"] not in done:
            todo.append(t)
    print(f"youtube todo: {len(todo)}", flush=True)

    sem = asyncio.Semaphore(12)
    lock = asyncio.Lock()
    counter = {"n": 0}
    t0 = time.time()
    fout = open(DATA / "texts.jsonl", "a", encoding="utf-8")
    async with httpx.AsyncClient(
            headers={"User-Agent": UA}, timeout=httpx.Timeout(15.0),
            follow_redirects=True, trust_env=False,
            proxy=os.environ.get("https_proxy") or None) as client:

        async def work(t: dict) -> None:
            url = t["url"]
            hist = yt_hist.get(url, {})
            title = hist.get("title") or t.get("title") or ""
            channel = hist.get("channel") or ""
            status = "ok"
            try:
                async with sem:
                    r = await client.get(
                        "https://www.youtube.com/oembed?url="
                        + quote(url, safe="") + "&format=json")
                if r.status_code == 200:
                    d = r.json()
                    title = d.get("title") or title
                    channel = d.get("author_name") or channel
                else:
                    status = f"oembed:{r.status_code}"
            except Exception as e:
                status = f"error:{type(e).__name__}"
            text = " ".join(x for x in [title, channel] if x)
            rec = {"url": url, "domain": "www.youtube.com",
                   "title": t.get("title") or title,
                   "page_title": title, "text": text,
                   "source": "youtube" if status == "ok" else "title_only",
                   "status": status, "visits": t.get("visits", 1),
                   "first": t.get("first", ""), "last": t.get("last", "")}
            async with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                counter["n"] += 1
                if counter["n"] % 500 == 0:
                    rate = counter["n"] / (time.time() - t0)
                    print(f"{counter['n']}/{len(todo)} ({rate:.1f}/s)",
                          flush=True)

        await asyncio.gather(*(work(t) for t in todo))
    fout.close()
    print(f"DONE {counter['n']} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
