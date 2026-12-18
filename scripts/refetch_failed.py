#!/usr/bin/env python3
"""Re-fetch the records that failed in the first pass: title_only records
with an error status plus fx_failed X posts.

Transport note: in the original environment an authenticated egress
proxy refused the CONNECT handshake from httpx/httpcore, so nearly
every HTTPS request failed. curl and urllib handled the proxy fine,
so this run fetches pages with urllib (in worker threads) and X posts
with the existing curl-based fx route. On a direct connection either
transport works.

Also fills YouTube metadata records that have no title/channel anywhere
(397 records) via the oEmbed endpoint; deleted/private videos stay empty.

Output: data/texts_refetch.jsonl (resumable). Merge afterwards with
scripts/merge_refetch.py.
"""
import asyncio
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_texts import MAX_TEXT, UA, clean, extract_youtube, fetch_fx

import trafilatura

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "data" / "texts.jsonl"
OUT = ROOT / "data" / "texts_refetch.jsonl"
WORKERS = 24
MAX_BYTES = 3_000_000


def decode_body(raw: bytes, charset: str | None) -> str:
    """Decode with the declared charset (aliasing Windows names Python
    does not know, e.g. windows-31j -> cp932); fall back to UTF-8 with
    replacement characters on any failure."""
    enc = {"windows-31j": "cp932", "shift_jis": "cp932",
           "shift-jis": "cp932"}.get((charset or "").lower(),
                                     charset or "utf-8")
    try:
        return raw.decode(enc)
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def fetch_http_sync(url: str, domain: str) -> dict:
    """Same full/thin/title_only contract as fetch_texts.fetch_http,
    but over urllib, which can talk to this VM's egress proxy."""
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Accept-Language": "ja,en;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            ctype = r.headers.get_content_type()
            charset = r.headers.get_content_charset() or "utf-8"
            raw = r.read(MAX_BYTES)
    except urllib.error.HTTPError as e:
        return {"page_title": "", "text": "", "source": "title_only",
                "status": f"error:HTTP{e.code}"}
    except Exception as e:
        return {"page_title": "", "text": "", "source": "title_only",
                "status": f"error:{type(e).__name__}"}
    if ctype != "text/html":
        return {"page_title": "", "text": "", "source": "title_only",
                "status": f"ctype:{ctype}"}
    html = decode_body(raw, charset)
    if "youtube.com" in domain:
        yt = extract_youtube(html)
        if yt:
            return {**yt, "status": "ok"}
    text = trafilatura.extract(html, favor_precision=True,
                               include_comments=False) or ""
    text = clean(text)
    if len(text) >= 200:
        return {"page_title": "", "text": text[:MAX_TEXT],
                "source": "full", "status": "ok"}
    mt = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    md = re.search(r'<meta[^>]+name="description"[^>]+content="([^"]*)"',
                   html, re.I)
    combo = clean((mt.group(1) if mt else "") + " " +
                  (md.group(1) if md else "") + " " + text)
    return {"page_title": clean(mt.group(1)) if mt else "",
            "text": combo[:MAX_TEXT], "source": "thin", "status": "ok"}


def fetch_oembed_sync(url: str) -> dict | None:
    api = "https://www.youtube.com/oembed?url=" + quote(url, safe="") \
        + "&format=json"
    req = urllib.request.Request(api, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    title = (d.get("title") or "").strip()
    if not title:
        return None
    return {"title": title, "channel": (d.get("author_name") or "").strip()}


async def main() -> None:
    recs: dict[str, dict] = {}
    for l in open(TEXTS, encoding="utf-8"):
        r = json.loads(l)
        recs[r["url"]] = r
    http_targets = [
        r for r in recs.values()
        if r.get("source") == "title_only"
        and ((r.get("status") or "").startswith("error:")
             or r.get("status") == "fx_failed")]
    yt_targets = [
        r for r in recs.values()
        if r.get("source") == "youtube"
        and not (r.get("title") or "").strip()
        and not (r.get("page_title") or "").strip()
        and not (r.get("channel") or "").strip()]
    done: set[str] = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            try:
                done.add(json.loads(l)["url"])
            except Exception:
                pass
    # Drop earlier failed attempts from the output so this run's results
    # are what counts (successful records from earlier runs are kept).
    # A crash mid-write can leave a partial final line; drop it too.
    if OUT.exists():
        kept_lines = []
        for l in open(OUT, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("source") != "title_only" \
                    and r.get("status") != "oembed_failed":
                kept_lines.append(l)
        with open(OUT, "w", encoding="utf-8") as f:
            f.writelines(kept_lines)
        done = {json.loads(l)["url"] for l in kept_lines}
    jobs = [("http", r) for r in http_targets if r["url"] not in done]
    jobs += [("yt", r) for r in yt_targets if r["url"] not in done]
    # The failed list follows the original run's order, so dead/slow
    # hosts cluster at the head; shuffle so responsive hosts interleave.
    random.Random(42).shuffle(jobs)
    print(f"http_targets={len(http_targets)} yt_targets={len(yt_targets)} "
          f"done={len(done)} todo={len(jobs)}", flush=True)

    queue: asyncio.Queue = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)
    dom_sems: dict[str, asyncio.Semaphore] = {}
    lock = asyncio.Lock()
    counter = {"n": 0, "improved": 0}
    t0 = time.time()
    fout = open(OUT, "a", encoding="utf-8")

    def dom_sem(d: str) -> asyncio.Semaphore:
        if d not in dom_sems:
            dom_sems[d] = asyncio.Semaphore(3)
        return dom_sems[d]

    async def write(rec: dict, improved: bool) -> None:
        async with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            counter["n"] += 1
            counter["improved"] += 1 if improved else 0
            if counter["n"] % 250 == 0:
                rate = counter["n"] / (time.time() - t0)
                print(f"{counter['n']}/{len(jobs)} improved="
                      f"{counter['improved']} ({rate:.1f}/s)", flush=True)

    async def worker() -> None:
        while True:
            try:
                kind, r = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            url, domain = r["url"], r["domain"]
            async with dom_sem(domain):
                if kind == "yt":
                    d = await asyncio.to_thread(fetch_oembed_sync, url)
                    if d:
                        rec = {"url": url, "domain": domain,
                               "title": r.get("title", ""),
                               "visits": r.get("visits"),
                               "first": r.get("first"),
                               "last": r.get("last"),
                               "page_title": d["title"],
                               "channel": d["channel"],
                               "text": (d["title"] + " "
                                        + d["channel"]).strip(),
                               "source": "youtube", "status": "metadata"}
                        await write(rec, True)
                    else:
                        rec = {**r, "status": "oembed_failed"}
                        await write(rec, False)
                elif domain == "x.com":
                    got = await fetch_fx(url)
                    res = ({**got, "status": "ok"} if got
                           else {"page_title": "", "text": "",
                                 "source": "title_only",
                                 "status": "fx_failed"})
                    rec = {"url": url, "domain": domain,
                           "title": r.get("title", ""),
                           "visits": r.get("visits"),
                           "first": r.get("first"),
                           "last": r.get("last"), **res}
                    await write(rec, res["source"] != "title_only")
                else:
                    res = await asyncio.to_thread(fetch_http_sync,
                                                  url, domain)
                    rec = {"url": url, "domain": domain,
                           "title": r.get("title", ""),
                           "visits": r.get("visits"),
                           "first": r.get("first"),
                           "last": r.get("last"), **res}
                    await write(rec, res["source"] != "title_only")

    await asyncio.gather(*(worker() for _ in range(WORKERS)))
    fout.close()
    print(f"DONE {counter['n']} improved={counter['improved']} "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
