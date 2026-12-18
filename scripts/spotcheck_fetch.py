#!/usr/bin/env python3
"""Spot-check: sample 20 random clustered URLs, re-fetch them now,
and verify the stored text actually matches the live page content."""
import html as ihtml
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_tweets_syn import syndication_token  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
SEED = 20261207
N = 20


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"\s+", "", s).lower()


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return ihtml.unescape(raw)


def curl(url: str, timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["curl", "-sL", "--compressed", "--max-time", str(timeout),
             "-A", UA, "-w", "\n%{http_code}", url],
            capture_output=True, timeout=timeout + 10)
        out = p.stdout.decode("utf-8", errors="replace")
        body, _, code = out.rpartition("\n")
        return int(code) if code.strip().isdigit() else 0, body[:3_000_000]
    except Exception as e:
        return -1, f"ERR {e}"


def pick_chunks(text: str, k: int = 3) -> list[str]:
    t = re.sub(r"\s+", " ", text or "").strip()
    if len(t) < 40:
        return [t] if len(t) >= 12 else []
    chunks = []
    for frac in (0.15, 0.5, 0.85):
        start = int(len(t) * frac)
        c = t[start:start + 30]
        if len(re.sub(r"[^0-9A-Za-z\u3040-\u30ff\u4e00-\u9fff]", "", c)) >= 10:
            chunks.append(c)
    return chunks[:k]


def main() -> None:
    points = [json.loads(l) for l in open(ROOT / "data/points_v2.jsonl", encoding="utf-8")]
    stored: dict[str, dict] = {}
    for l in open(ROOT / "data/texts.jsonl", encoding="utf-8"):
        d = json.loads(l)
        stored[d["url"]] = d  # last wins (refetch merge order)
    tweets: dict[str, dict] = {}
    tp = ROOT / "data/tweet_texts.jsonl"
    if tp.exists():
        for l in open(tp, encoding="utf-8"):
            d = json.loads(l)
            if d.get("url"):
                tweets[d["url"]] = d

    rng = random.Random(SEED)
    sample = rng.sample(points, N)
    results = []
    for i, pt in enumerate(sample, 1):
        url = pt["url"]
        rec = stored.get(url) or tweets.get(url) or {}
        text = rec.get("text", "") or ""
        row = {"n": i, "url": url, "cluster": pt["cluster"],
               "source_pt": pt.get("source", ""), "source_rec": rec.get("source", ""),
               "title_hist": pt.get("title", ""), "text_len": len(text),
               "http": None, "chunk_hits": None, "chunks": 0,
               "title_hit": None, "verdict": "", "note": ""}
        if not url.startswith("http"):
            row["verdict"] = "対象外"
            row["note"] = "http(s) 以外のURL"
            results.append(row)
            continue

        m = re.search(r"(?:twitter\.com|x\.com)/[^/]+/status/(\d+)", url)
        yt = re.search(r"youtube\.com/watch\?v=([\w-]{6,})", url)
        if m:  # tweet: syndication API
            code, body = curl(f"https://cdn.syndication.twimg.com/tweet-result?id={m.group(1)}&lang=en&token={syndication_token(m.group(1))}")
            row["http"] = code
            if code == 200 and body.strip().startswith("{"):
                try:
                    tw = json.loads(body)
                    live = norm(tw.get("text", ""))
                    row["title_hit"] = None
                    chunks = pick_chunks(text)
                    row["chunks"] = len(chunks)
                    row["chunk_hits"] = sum(1 for c in chunks if norm(c) in live)
                    row["verdict"] = "OK" if row["chunk_hits"] and row["chunk_hits"] >= 1 else "不一致"
                    if not chunks:
                        row["verdict"] = "判定材料なし"
                except Exception:
                    row["verdict"] = "取得失敗"
            else:
                row["verdict"] = "取得失敗"
                row["note"] = "ツイート削除/取得不可の可能性"
        elif yt:  # youtube: oEmbed for title/author + watch page for description
            code, body = curl(f"https://www.youtube.com/oembed?url={url}&format=json")
            row["http"] = code
            live_title, live_author = "", ""
            if code == 200:
                try:
                    oe = json.loads(body)
                    live_title, live_author = oe.get("title", ""), oe.get("author_name", "")
                except Exception:
                    pass
            stored_title = rec.get("page_title") or pt.get("title", "")
            row["title_hit"] = bool(live_title) and norm(stored_title)[:20] in norm(live_title) or norm(live_title)[:20] in norm(stored_title) and bool(live_title)
            chunks = pick_chunks(text)
            row["chunks"] = len(chunks)
            hits = 0
            if chunks:
                _, page = curl(url)
                live_text = norm(html_to_text(page))
                hits = sum(1 for c in chunks if norm(c) in live_text)
            row["chunk_hits"] = hits
            if row["title_hit"] and (not chunks or hits >= 1):
                row["verdict"] = "OK"
            elif row["title_hit"]:
                row["verdict"] = "タイトルのみ一致"
                row["note"] = "概要欄テキストは現ページで未確認"
            elif code == 200:
                row["verdict"] = "不一致"
            else:
                row["verdict"] = "取得失敗"
                row["note"] = "動画削除/非公開の可能性"
        else:  # generic web page
            code, body = curl(url)
            row["http"] = code
            if code <= 0 or body.startswith("ERR"):
                row["verdict"] = "取得失敗"
                row["note"] = body[:60] if body else "no response"
                results.append(row)
                continue
            live_text = norm(html_to_text(body))
            tm = re.search(r"(?is)<title[^>]*>(.*?)</title>", body)
            live_title = ihtml.unescape(tm.group(1)) if tm else ""
            stored_title = rec.get("page_title") or ""
            if stored_title:
                row["title_hit"] = norm(stored_title)[:16] in norm(live_title) or norm(live_title)[:16] in norm(stored_title)
            chunks = pick_chunks(text)
            row["chunks"] = len(chunks)
            row["chunk_hits"] = sum(1 for c in chunks if norm(c) in live_text)
            if row["chunks"] == 0:
                row["verdict"] = "判定材料なし"
                row["note"] = f"保存テキストが短い（{len(text)}字）"
            elif row["chunk_hits"] >= 2:
                row["verdict"] = "OK"
            elif row["chunk_hits"] == 1:
                row["verdict"] = "部分一致"
                row["note"] = "ページ更新で一部変わった可能性"
            else:
                row["verdict"] = "不一致"
                row["note"] = f"HTTP {code}, 現ページに保存テキストの断片なし"
            if code >= 400:
                row["verdict"] = "取得失敗"
                row["note"] = f"HTTP {code}"
        results.append(row)
        print(f"[{i}/{N}] {row['verdict']} cluster={row['cluster']} {url[:80]}", flush=True)

    out = ROOT / "output/spotcheck.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"seed": SEED, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print("\n== 集計 ==", dict(Counter(r["verdict"] for r in results)))


if __name__ == "__main__":
    main()
