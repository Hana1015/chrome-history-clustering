#!/usr/bin/env python3
"""Select fetch targets from data/urls.jsonl.

Excludes app/auth/search pages that are not articles. X is limited to
/status/ posts, YouTube to /watch and /shorts/ pages. Writes
data/targets.jsonl and prints a summary.
"""
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "urls.jsonl"
OUT = ROOT / "data" / "targets.jsonl"

EXCLUDE_DOMAINS = {
    "mail.google.com", "chatgpt.com",
    "accounts.google.com", "myaccount.google.com", "www.google.com",
    "docs.google.com", "drive.google.com", "duckduckgo.com",
    "search.rakuten.co.jp", "www.bing.com", "search.yahoo.co.jp",
    "calendar.google.com", "photos.google.com", "translate.google.com",
    # Add your own university / intranet / auth-required domains here.
}
X_STATUS = re.compile(r"^/[^/]+/status/\d+$")
PRIVATE_IP = re.compile(r"^(192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.|127\.|localhost)")


def keep(url: str, domain: str) -> bool:
    if domain in EXCLUDE_DOMAINS:
        return False
    if PRIVATE_IP.match(domain):
        return False
    p = urlsplit(url)
    if domain == "x.com":
        return bool(X_STATUS.match(p.path))
    if domain in ("www.youtube.com", "youtube.com", "m.youtube.com"):
        return p.path == "/watch" or p.path.startswith("/shorts/")
    return True


def main() -> None:
    total = kept = 0
    with open(SRC, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
        for line in fin:
            e = json.loads(line)
            total += 1
            if keep(e["url"], e["domain"]):
                kept += 1
                fout.write(line)
    print(f"unique URLs: {total}, targets: {kept}, excluded: {total - kept}")


if __name__ == "__main__":
    main()
