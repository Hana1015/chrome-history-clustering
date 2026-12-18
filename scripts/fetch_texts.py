#!/usr/bin/env python3
"""Fetch full text for every target URL (resumable).

Writes one JSON object per completed URL to data/texts.jsonl:
  {url, domain, title, page_title, text, source, status}
source: full | thin | title_only | fx | youtube
Already-recorded URLs are skipped, so re-running resumes where it stopped.
"""
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "data" / "targets.jsonl"
OUT = ROOT / "data" / "texts.jsonl"
MAX_TEXT = 6000
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/120.0 Safari/537.36")

import trafilatura


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


async def fetch_fx(url: str) -> dict | None:
    """Fetch an X post through the fxtwitter API using curl (its TLS
    fingerprint passes the CDN check that blocks Python HTTP clients)."""
    m = re.search(r"/status/(\d+)", url)
    if not m:
        return None
    api = f"https://api.fxtwitter.com/status/{m.group(1)}?x=1"
    proc = await asyncio.create_subprocess_exec(
        "curl", "-s", "-m", "25", "-A", UA, api,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
    except asyncio.TimeoutError:
        proc.kill()
        return None
    try:
        d = json.loads(out)
    except Exception:
        return None
    if d.get("code") != 200:
        return None
    t = d.get("tweet") or {}
    author = (t.get("author") or {}).get("screen_name", "")
    text = t.get("text") or ""
    q = t.get("quote") or {}
    if q.get("text"):
        text += "\n" + (q.get("text") or "")
    return {"page_title": f"@{author}", "text": clean(text), "source": "fx"}


def extract_youtube(html: str) -> dict | None:
    m = re.search(r'"shortDescription":"((?:[^"\\]|\\.)*)"', html)
    t = re.search(r'"title":"((?:[^"\\]|\\.)*)"', html)
    desc = ""
    if m:
        try:
            desc = json.loads(f'"{m.group(1)}"')
        except Exception:
            desc = m.group(1)
    title = ""
    if t:
        try:
            title = json.loads(f'"{t.group(1)}"')
        except Exception:
            title = t.group(1)
    if not (title or desc):
        return None
    return {"page_title": clean(title),
            "text": clean(title + "\n" + desc)[:MAX_TEXT], "source": "youtube"}


async def fetch_http(client: httpx.AsyncClient, url: str, domain: str) -> dict:
    try:
        r = await client.get(url)
        r.raise_for_status()
    except Exception as e:
        return {"page_title": "", "text": "", "source": "title_only",
                "status": f"error:{type(e).__name__}"}
    ctype = r.headers.get("content-type", "")
    if "html" not in ctype:
        return {"page_title": "", "text": "", "source": "title_only",
                "status": f"ctype:{ctype[:40]}"}
    html = r.text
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
    # thin page: fall back to <title> + meta description
    mt = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    md = re.search(r'<meta[^>]+name="description"[^>]+content="([^"]*)"',
                   html, re.I)
    combo = clean((mt.group(1) if mt else "") + " " +
                  (md.group(1) if md else "") + " " + text)
    return {"page_title": clean(mt.group(1)) if mt else "",
            "text": combo[:MAX_TEXT], "source": "thin", "status": "ok"}


async def main() -> None:
    targets = [json.loads(l) for l in open(TARGETS, encoding="utf-8")]
    done: set[str] = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            try:
                done.add(json.loads(l)["url"])
            except Exception:
                pass
    todo = [t for t in targets if t["url"] not in done]
    print(f"targets={len(targets)} done={len(done)} todo={len(todo)}",
          flush=True)

    sem = asyncio.Semaphore(24)
    dom_sems: dict[str, asyncio.Semaphore] = {}
    lock = asyncio.Lock()
    counter = {"n": 0}
    t0 = time.time()

    def dom_sem(d: str) -> asyncio.Semaphore:
        if d not in dom_sems:
            dom_sems[d] = asyncio.Semaphore(3)
        return dom_sems[d]

    fout = open(OUT, "a", encoding="utf-8")
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    async with httpx.AsyncClient(
            headers={"User-Agent": UA, "Accept-Language": "ja,en;q=0.8"},
            timeout=httpx.Timeout(15.0), follow_redirects=True,
            limits=limits, trust_env=False,
            proxy=os.environ.get("https_proxy") or None) as client:

        async def work(t: dict) -> None:
            url, domain = t["url"], t["domain"]
            async with sem, dom_sem(domain):
                if domain == "x.com":
                    res = await fetch_fx(url)
                    if res is None:
                        res = {"page_title": "", "text": "",
                               "source": "title_only", "status": "fx_failed"}
                    else:
                        res = {**res, "status": "ok"}
                else:
                    res = await fetch_http(client, url, domain)
            rec = {"url": url, "domain": domain, "title": t["title"],
                   "visits": t["visits"], "first": t["first"],
                   "last": t["last"], **res}
            async with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                counter["n"] += 1
                if counter["n"] % 250 == 0:
                    rate = counter["n"] / (time.time() - t0)
                    print(f"{counter['n']}/{len(todo)} "
                          f"({rate:.1f}/s)", flush=True)

        await asyncio.gather(*(work(t) for t in todo))
    fout.close()
    print(f"DONE {counter['n']} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
