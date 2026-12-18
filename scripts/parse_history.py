#!/usr/bin/env python3
"""Parse the History Trends Unlimited TSV export.

Aggregates visits per normalized URL and writes data/urls.jsonl plus a
stats summary to stdout.
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "history_raw.tsv"
OUT = ROOT / "data" / "urls.jsonl"

SKIP_SCHEMES = {"chrome-extension", "chrome", "about", "file", "data", "blob",
                "view-source", "devtools", "edge", "brave"}


def normalize(url: str) -> str:
    try:
        p = urlsplit(url)
    except ValueError:
        return url
    # drop fragment; keep scheme/netloc/path/query
    return urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))


def main() -> None:
    rows = 0
    agg: dict[str, dict] = {}
    with open(SRC, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 8:
                continue
            url, _d1, _d2, _ts, dt, _n, vtype, title = row[:8]
            rows += 1
            if not url.startswith(("http://", "https://")):
                continue
            nurl = normalize(url)
            e = agg.get(nurl)
            if e is None:
                e = agg[nurl] = {
                    "url": nurl,
                    "domain": urlsplit(nurl).netloc.lower(),
                    "title": title,
                    "visits": 0,
                    "first": dt,
                    "last": dt,
                }
            e["visits"] += 1
            if dt < e["first"]:
                e["first"] = dt
            if dt >= e["last"]:
                e["last"] = dt
                if title:
                    e["title"] = title

    with open(OUT, "w", encoding="utf-8") as f:
        for e in sorted(agg.values(), key=lambda x: x["url"]):
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    domains = Counter(e["domain"] for e in agg.values())
    print(f"total rows: {rows}")
    print(f"unique http(s) URLs: {len(agg)}")
    print("top 40 domains by unique URLs:")
    for d, c in domains.most_common(40):
        print(f"  {c:6d}  {d}")


if __name__ == "__main__":
    main()
