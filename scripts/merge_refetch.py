#!/usr/bin/env python3
"""Merge texts_refetch.jsonl into texts.jsonl: a refetched record
replaces the original only when its assembled embedding input is
strictly longer (more content than the title-only fallback). The
original file is backed up to data/texts_v1_backup.jsonl (first run
only). Writes data/changed_urls.json for embed_patch.py.

Records that are still failures after the refetch (source title_only,
or a YouTube metadata record with no title/channel at all) are NOT
kept for clustering: they are written to data/failed_list.jsonl and
data/excluded_urls.json so embed_patch.py drops their rows.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_texts import build_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TEXTS = DATA / "texts.jsonl"
REFETCH = DATA / "texts_refetch.jsonl"
BACKUP = DATA / "texts_v1_backup.jsonl"


def main() -> None:
    yt_hist = {}
    yh = DATA / "youtube_history.jsonl"
    if yh.exists():
        for l in open(yh, encoding="utf-8"):
            e = json.loads(l)
            yt_hist[e["url"]] = e

    # Idempotent: once a backup exists it is the pristine source, so
    # re-running after a partial rebuild gives the same result.
    src = BACKUP if BACKUP.exists() else TEXTS
    originals = []
    for l in open(src, encoding="utf-8"):
        originals.append(json.loads(l))
    refetched = {}
    for l in open(REFETCH, encoding="utf-8"):
        r = json.loads(l)
        refetched[r["url"]] = r

    changed = []
    merged = []
    for r in originals:
        new = refetched.get(r["url"])
        if new is not None and new.get("source") != "title_only" \
                and not new.get("status", "").endswith("_failed"):
            if len(build_input(new, yt_hist)) > len(build_input(r, yt_hist)):
                merged.append(new)
                changed.append(r["url"])
                continue
        merged.append(r)

    def is_failed(r: dict) -> bool:
        if r.get("source") == "title_only":
            return True
        if r.get("source") == "youtube":
            ch = (r.get("channel") or "").strip() or \
                (yt_hist.get(r["url"], {}).get("channel") or "").strip()
            if not (r.get("title") or "").strip() \
                    and not (r.get("page_title") or "").strip() and not ch:
                return True
        return False

    failed = [r for r in merged if is_failed(r)]
    failed_urls = {r["url"] for r in failed}
    kept = [r for r in merged if r["url"] not in failed_urls]
    changed = [u for u in changed if u not in failed_urls]

    if not BACKUP.exists():
        BACKUP.write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in originals),
            encoding="utf-8")
    with open(TEXTS, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA / "failed_list.jsonl", "w", encoding="utf-8") as f:
        for r in failed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA / "excluded_urls.json", "w", encoding="utf-8") as f:
        json.dump(sorted(failed_urls), f)
    with open(DATA / "changed_urls.json", "w", encoding="utf-8") as f:
        json.dump(changed, f)
    print(f"merged: {len(merged)} records, replaced: {len(changed)}, "
          f"failed/excluded: {len(failed)}, kept for clustering: {len(kept)}")

    # Human-readable failed list (the deliverable the user asked for:
    # failures are reported separately instead of being clustered).
    from collections import Counter
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    by_status = Counter(r.get("status") or "?" for r in failed)
    by_domain = Counter(r.get("domain") or "?" for r in failed)
    lines = ["# 取得失敗リスト（クラスタリングから除外）", "",
             f"合計: {len(failed)} 件", "", "## 理由別", ""]
    for s, n in by_status.most_common():
        lines.append(f"- {s}: {n}")
    lines += ["", "## ドメイン別（上位30）", ""]
    for d, n in by_domain.most_common(30):
        lines.append(f"- {d}: {n}")
    lines += ["", "## URL一覧", ""]
    for r in sorted(failed, key=lambda r: (r.get("domain") or "",
                                            r["url"])):
        title = (r.get("title") or "").strip()
        suffix = f" — {title}" if title else ""
        lines.append(f"- [{r.get('domain', '')}] {r['url']}{suffix}")
    with open(out_dir / "failed_list.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"failed list written: {out_dir / 'failed_list.md'}")


if __name__ == "__main__":
    main()
