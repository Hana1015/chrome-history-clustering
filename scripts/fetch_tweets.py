"""Fetch tweet contents via fxtwitter for every clustered x.com status doc.

Resumable: URLs already in data/tweet_texts.jsonl are skipped.
Uses urllib (httpx cannot traverse this VM's egress proxy).
"""

import concurrent.futures
import json
import re
import threading
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "tweet_texts.jsonl"
UA = {"User-Agent": "Mozilla/5.0"}


def sid(u):
    m = re.search(r"/status/(\d+)", u)
    return m.group(1) if m else None


def fetch(u):
    i = sid(u)
    if not i:
        return {"url": u, "error": "no_id"}
    req = urllib.request.Request(f"https://api.fxtwitter.com/status/{i}?x=1", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
    except Exception as e:
        return {"url": u, "id": i, "error": str(e)[:120]}
    t = d.get("tweet") or {}
    author = t.get("author") or {}
    q = t.get("quote") or {}
    return {
        "url": u,
        "id": i,
        "author": author.get("screen_name", ""),
        "name": author.get("name", ""),
        "text": t.get("text") or "",
        "quote_text": q.get("text") or "",
    }


def main():
    urls = json.loads((DATA / "emb_urls.json").read_text())
    targets = [u for u in urls if "x.com" in u and "/status/" in u]
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            done.add(json.loads(line)["url"])
    todo = [u for u in targets if u not in done]
    print(f"targets {len(targets)}, already fetched {len(done)}, todo {len(todo)}", flush=True)
    lock = threading.Lock()
    n_ok = n_err = 0
    with open(OUT, "a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for j, res in enumerate(ex.map(fetch, todo)):
                with lock:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                if "error" in res:
                    n_err += 1
                else:
                    n_ok += 1
                if (j + 1) % 500 == 0:
                    print(f"{j + 1}/{len(todo)} ok={n_ok} err={n_err}", flush=True)
    print(f"done: ok={n_ok} err={n_err}", flush=True)


if __name__ == "__main__":
    main()
