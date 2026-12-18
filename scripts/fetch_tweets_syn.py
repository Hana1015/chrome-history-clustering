"""Fetch tweet contents via Twitter's syndication API
(cdn.syndication.twimg.com/tweet-result), which is reachable from this
VM while fxtwitter/vxtwitter are blocked (403). Same output schema and
resume behaviour as fetch_tweets.py; writes data/tweet_texts.jsonl.
"""

import concurrent.futures
import json
import math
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


def syndication_token(tweet_id):
    """Token expected by the syndication endpoint (same derivation the
    official embed widget uses; not a credential)."""
    n = (int(tweet_id) / 1e15) * math.pi
    # JS Number#toString(36) for the fractional part, minus "0." and "."
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    frac = n - int(n)
    out = ""
    for _ in range(20):
        frac *= 36
        d = int(frac)
        out += digits[d]
        frac -= d
        if frac == 0:
            break
    return out.replace("0", "")


def fetch(u):
    i = sid(u)
    if not i:
        return {"url": u, "error": "no_id"}
    api = (f"https://cdn.syndication.twimg.com/tweet-result?id={i}&lang=en"
           f"&token={syndication_token(i)}")
    req = urllib.request.Request(api, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
    except Exception as e:
        return {"url": u, "id": i, "error": str(e)[:120]}
    if d.get("__typename") == "TweetTombstone" or "text" not in d:
        return {"url": u, "id": i, "error": "tombstone"}
    user = d.get("user") or {}
    q = d.get("quoted_tweet") or {}
    return {
        "url": u,
        "id": i,
        "author": user.get("screen_name", ""),
        "name": user.get("name", ""),
        "text": d.get("text") or "",
        "quote_text": q.get("text") or "",
    }


def main():
    urls = json.loads((DATA / "emb_urls.json").read_text())
    targets = [u for u in urls if "x.com" in u and "/status/" in u]
    prev_ok = {}
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                prev_ok[r["url"]] = r
    todo = [u for u in targets if u not in prev_ok]
    print(f"targets {len(targets)}, already ok {len(prev_ok)}, todo {len(todo)}", flush=True)
    lock = threading.Lock()
    n_ok = n_err = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for r in prev_ok.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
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
