#!/usr/bin/env python3
"""Fetch original-language subtitles for all corpus YouTube videos via yt-dlp.

- Resumable: results are recorded in data/subtitles_index.jsonl; videos with a
  final status (ok / no_subs / dead) are skipped, botcheck / error are retried.
- Budgeted: --budget-seconds stops cleanly after the given wall-clock budget
  (for cron-driven chunked runs). --limit caps the number of videos per run.
- Sequential by default; --workers N fetches N videos concurrently (each
  worker keeps the ~sleep + jitter pacing between its own requests).
- Plain-text subtitles are written to data/subtitles/<video_id>.txt
  (timestamps/tags stripped, rolling auto-caption duplicates removed).
- Progress summary is rewritten to output/ytdlp_subtitles_state.md each flush.
"""
import argparse
import html
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "data" / "subtitle_targets.jsonl"
INDEX = ROOT / "data" / "subtitles_index.jsonl"
SUBDIR = ROOT / "data" / "subtitles"
STATE = ROOT / "output" / "ytdlp_subtitles_state.md"
YTDLP = shutil.which("yt-dlp") or str(Path.home() / ".local" / "bin" / "yt-dlp")
SUB_LANGS = "ja-orig,en-orig,ja,en"
LANG_PREF = ["ja-orig", "ja", "en-orig", "en"]
FINAL = {"ok", "no_subs", "dead"}
JST = timezone(timedelta(hours=9))

BOT_PATTERNS = ["sign in to confirm you’re not a bot", "sign in to confirm you're not a bot",
                "please sign in", "http error 429", "too many requests"]
DEAD_PATTERNS = ["video unavailable", "this video is unavailable", "private video", "this video is no longer available",
                 "has been removed", "account associated with this video has been terminated",
                 "this video is private", "http error 404",
                 "confirm your age", "available in your country", "members-only",
                 "live stream recording is not available"]


def now_iso() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S JST")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def vtt_to_text(vtt: str) -> str:
    lines: list[str] = []
    raw = vtt.replace("\r\n", "\n").split("\n")
    i = 0
    # skip header block
    while i < len(raw) and raw[i].strip() != "":
        i += 1
    i += 1
    prev_was_ts = False
    for line in raw[i:]:
        s = line.strip()
        if "-->" in s:
            prev_was_ts = True
            continue
        if s == "" or s.startswith("NOTE") or s.startswith("Kind:") or s.startswith("Language:"):
            continue
        if not prev_was_ts and re.fullmatch(r"[\w-]+", s) and not re.search(r"[ 　、。]", s):
            # possible cue identifier; only skip if it contains no sentence chars
            # (kept conservative: single token lines right before a timestamp are
            # handled because the next iteration sees the timestamp)
            pass
        prev_was_ts = False
        s = re.sub(r"<[^>]+>", "", s)
        s = html.unescape(s).strip()
        if s:
            lines.append(s)
    # rolling-caption dedupe
    out: list[str] = []
    for s in lines:
        if out and s == out[-1]:
            continue
        if out and s.startswith(out[-1]) and len(s) > len(out[-1]):
            out[-1] = s  # rolling growth: replace with the longer line
            continue
        if out and out[-1].startswith(s):
            continue  # prefix of previous line (already covered)
        out.append(s)
    return "\n".join(out)


def classify(output: str) -> str:
    low = output.lower()
    # NOTE: dead first. A "Private video" error also contains "please sign in"
    # (\"...please sign in. Use --cookies-from-browser...\"), which used to match
    # BOT_PATTERNS and misclassify private videos as botcheck, retrying them
    # forever. Per the 2026-12-08 decision, private/unavailable/age-gated/
    # country-restricted/members-only videos are dead, not retried.
    if any(p in low for p in DEAD_PATTERNS):
        return "dead"
    if any(p in low for p in BOT_PATTERNS):
        return "botcheck"
    return "error"


def fetch_one(video_id: str, url: str, tmpdir: Path) -> dict:
    cmd = [YTDLP, "--impersonate", "chrome", "--skip-download",
           "--write-subs", "--write-auto-subs",
           "--sub-langs", SUB_LANGS, "--sub-format", "vtt/best",
           "--no-playlist", "--socket-timeout", "30",
           "-o", str(tmpdir / "%(id)s.%(ext)s"), url]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return {"status": "error", "note": "timeout 150s"}
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "note": f"{type(e).__name__}: {e}"}

    vtts = sorted(tmpdir.glob(f"{video_id}.*.vtt"))
    if vtts:
        by_lang = {}
        for v in vtts:
            lang = v.name[len(video_id) + 1:-len(".vtt")]
            by_lang[lang] = v
        chosen = next((lg for lg in LANG_PREF if lg in by_lang), sorted(by_lang)[0])
        text = vtt_to_text(by_lang[chosen].read_text(encoding="utf-8", errors="replace"))
        if text.strip():
            SUBDIR.mkdir(parents=True, exist_ok=True)
            (SUBDIR / f"{video_id}.txt").write_text(text, encoding="utf-8")
            return {"status": "ok", "lang": chosen, "chars": len(text),
                    "langs": sorted(by_lang)}
        return {"status": "no_subs", "note": "vtt downloaded but empty after cleanup",
                "langs": sorted(by_lang)}
    low = output.lower()
    if "has no subtitles" in low or "no automatic captions" in low or "there are no subtitles" in low:
        return {"status": "no_subs"}
    if proc.returncode == 0:
        return {"status": "no_subs", "note": "no matching subtitle tracks"}
    status = classify(output)
    note = ""
    for line in output.splitlines():
        if "ERROR" in line:
            note = line.strip()[:200]
            break
    return {"status": status, "note": note or f"exit {proc.returncode}"}


def write_state(targets: list[dict], index: dict[str, dict], run_stats: dict) -> None:
    from collections import Counter
    counts = Counter(r["status"] for r in index.values())
    total = len(targets)
    done = sum(counts[s] for s in FINAL)
    retryable = counts["botcheck"] + counts["error"]
    remaining = total - len(index) + retryable
    avg = run_stats.get("avg_sec")
    eta = ""
    if avg:
        eta_min = avg * remaining / 60
        eta = f"約 {eta_min:,.0f} 分（約 {eta_min/60:,.1f} 時間）"
    lines = [
        "# yt-dlp 字幕一括取得 進捗",
        "",
        f"- 更新: {now_iso()}",
        f"- 対象動画総数: {total:,}",
        f"- 処理済み（最終ステータス）: {done:,}",
        f"- 内訳: ok {counts['ok']:,} / no_subs {counts['no_subs']:,} / dead {counts['dead']:,}",
        f"- 再試行待ち: botcheck {counts['botcheck']:,} / error {counts['error']:,}",
        f"- 残り（未処理＋再試行）: {remaining:,}",
    ]
    if run_stats:
        lines += [
            f"- 直近の実行: {run_stats['processed']} 件を {run_stats['elapsed']:.0f} 秒で処理"
            f"（平均 {run_stats['avg_sec']:.1f} 秒/件）" if run_stats.get("avg_sec") else
            "- 直近の実行: 処理なし",
        ]
    if eta:
        lines.append(f"- 完走見込み（残りを直近の平均速度で処理した場合）: {eta}")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_index(index: dict[str, dict]) -> None:
    tmp = INDEX.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for vid in sorted(index):
            f.write(json.dumps(index[vid], ensure_ascii=False) + "\n")
    tmp.replace(INDEX)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    targets = load_jsonl(TARGETS)
    index: dict[str, dict] = {}
    for rec in load_jsonl(INDEX):
        index[rec["video_id"]] = rec

    todo = [t for t in targets
            if index.get(t["video_id"], {}).get("status") not in FINAL]
    if args.limit:
        todo = todo[:args.limit]
    print(f"targets={len(targets)} already_final={len(targets)-len([t for t in targets if index.get(t['video_id'],{}).get('status') not in FINAL])} todo_this_run={len(todo)}", flush=True)

    start = time.time()
    processed = 0

    def record(t: dict, res: dict) -> None:
        nonlocal processed
        vid = t["video_id"]
        prev = index.get(vid, {})
        rec = {"video_id": vid, "status": res["status"],
               "lang": res.get("lang"), "chars": res.get("chars", 0),
               "attempts": prev.get("attempts", 0) + 1,
               "updated": now_iso()}
        if res.get("langs"):
            rec["langs"] = res["langs"]
        if res.get("note"):
            rec["note"] = res["note"]
        index[vid] = rec
        processed += 1
        print(f"[{processed}] {vid} -> {res['status']}"
              f"{' lang=' + str(res.get('lang')) if res.get('lang') else ''}"
              f"{' chars=' + str(res.get('chars')) if res.get('chars') else ''}", flush=True)
        if processed % 10 == 0:
            save_index(index)
            elapsed = time.time() - start
            write_state(targets, index, {"processed": processed, "elapsed": elapsed,
                                         "avg_sec": elapsed / processed})

    with tempfile.TemporaryDirectory(prefix="ytdlp_subs_") as td:
        tmpbase = Path(td)
        if args.workers <= 1:
            for t in todo:
                if args.budget_seconds and time.time() - start > args.budget_seconds:
                    print("budget exhausted, stopping", flush=True)
                    break
                if processed > 0:
                    time.sleep(args.sleep + random.uniform(0, 1.5))
                vid = t["video_id"]
                vdir = tmpbase / vid
                vdir.mkdir(exist_ok=True)
                record(t, fetch_one(vid, t["url"], vdir))
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def work(t: dict) -> tuple[dict, dict]:
                vid = t["video_id"]
                vdir = tmpbase / vid
                vdir.mkdir(exist_ok=True)
                res = fetch_one(vid, t["url"], vdir)
                time.sleep(args.sleep + random.uniform(0, 1.5))
                return t, res

            queue = list(todo)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                inflight = set()
                while queue or inflight:
                    while (queue and len(inflight) < args.workers * 3
                           and not (args.budget_seconds
                                    and time.time() - start > args.budget_seconds)):
                        inflight.add(ex.submit(work, queue.pop(0)))
                    if not inflight:
                        break
                    for fut in as_completed(list(inflight)):
                        inflight.discard(fut)
                        t, res = fut.result()
                        record(t, res)
                        break
            if queue:
                print(f"budget exhausted, stopping ({len(queue)} left for next run)",
                      flush=True)
    save_index(index)
    elapsed = time.time() - start
    stats = {"processed": processed, "elapsed": elapsed,
             "avg_sec": (elapsed / processed) if processed else None}
    write_state(targets, index, stats)
    print(f"done: processed={processed} elapsed={elapsed:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
