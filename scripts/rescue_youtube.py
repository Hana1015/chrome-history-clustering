#!/usr/bin/env python3
"""Rescue the 1,795 YouTube records whose stored text is just the URL
(text == url, status == 'metadata' in data/texts.jsonl) by re-fetching
title + channel with yt-dlp (--impersonate chrome is required on this VM,
otherwise requests time out through the egress proxy).

Results are appended to output/rescue_results.jsonl, one JSON object per
attempt: {url, video_id, status: ok|dead|bot|error, title, channel,
attempt, error}. Resumable: URLs with a final status are skipped.
Pass 1 covers every target; pass 2 retries bot/error outcomes once.
Dead = the video is gone (unavailable / private / terminated account).
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "data" / "texts.jsonl"
RESULTS = ROOT / "output" / "rescue_results.jsonl"
PROGRESS = ROOT / "output" / "rescue_progress.json"
YTDLP = str(Path.home() / ".local" / "bin" / "yt-dlp")
BATCH = 20

DEAD_PATTERNS = (
    "video unavailable", "this video is unavailable", "private video",
    "no longer available", "account associated with this video has been terminated",
    "this video has been removed", "video has been removed",
    "confirm your age",  # age gate: unrecoverable without login
)
BOT_PATTERNS = ("not a bot", "not a robot", "unusual traffic")


def video_id(url: str) -> str:
    m = re.search(r"(?:v=|/shorts/|youtu\.be/)([\w-]{6,})", url)
    return m.group(1) if m else url


def classify(err_line: str) -> str:
    low = err_line.lower()
    # DEAD first: the private-video message also contains "please sign in"
    if any(p in low for p in DEAD_PATTERNS):
        return "dead"
    if any(p in low for p in BOT_PATTERNS):
        return "bot"
    return "error"


def run_batch(urls: list[str]) -> tuple[dict, dict]:
    """Returns (ok_by_id, err_by_id)."""
    cmd = [YTDLP, "--impersonate", "chrome", "--skip-download", "--no-playlist",
           "--ignore-errors", "--no-warnings", "--sleep-requests", "1",
           "--socket-timeout", "30",
           "--print", "%(id)s\t%(title)s\t%(channel)s"] + urls
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        out, err = p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = "TIMEOUT"
    ok = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            ok[parts[0]] = (parts[1], parts[2])
        elif len(parts) == 2:
            ok[parts[0]] = (parts[1], "")
    errs = {}
    for line in err.splitlines():
        m = re.search(r"\[youtube\] ([\w-]{6,}):", line)
        if m:
            errs[m.group(1)] = line.strip()
    return ok, errs


def load_targets() -> list[dict]:
    targets = []
    for l in open(TEXTS, encoding="utf-8"):
        d = json.loads(l)
        if d.get("text") == d.get("url") and d.get("status") == "metadata":
            targets.append({"url": d["url"], "video_id": video_id(d["url"])})
    return targets


def load_done() -> dict:
    """video_id -> best result so far (ok/dead are final)."""
    done = {}
    if RESULTS.exists():
        for l in open(RESULTS, encoding="utf-8"):
            r = json.loads(l)
            prev = done.get(r["video_id"])
            if prev is None or prev["status"] not in ("ok", "dead"):
                done[r["video_id"]] = r
    return done


def append_result(rec: dict) -> None:
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


SHARD = (0, 1)  # (index, count); set from argv in main()


def do_pass(targets: list[dict], attempt: int) -> None:
    t0 = time.time()
    for bi in range(0, len(targets), BATCH):
        batch = targets[bi:bi + BATCH]
        ok, errs = run_batch([t["url"] for t in batch])
        for t in batch:
            vid = t["video_id"]
            if vid in ok:
                title, channel = ok[vid]
                append_result({"url": t["url"], "video_id": vid, "status": "ok",
                               "title": title, "channel": channel,
                               "attempt": attempt, "error": ""})
            else:
                line = errs.get(vid, "")
                status = classify(line) if line else "error"
                append_result({"url": t["url"], "video_id": vid, "status": status,
                               "title": "", "channel": "",
                               "attempt": attempt, "error": line[:300]})
        done_n = min(bi + BATCH, len(targets))
        rate = done_n / max(time.time() - t0, 1)
        prog = PROGRESS if SHARD[1] == 1 else PROGRESS.with_name(f"rescue_progress_{SHARD[0]}.json")
        prog.write_text(json.dumps(
            {"shard": SHARD, "attempt": attempt, "done": done_n, "total": len(targets),
             "rate_per_s": round(rate, 3)}, ensure_ascii=False))
        print(f"shard{SHARD[0]} pass{attempt} {done_n}/{len(targets)} ({rate:.2f}/s)", flush=True)


def main() -> None:
    global SHARD
    if len(sys.argv) >= 3:
        SHARD = (int(sys.argv[1]), int(sys.argv[2]))
    targets = load_targets()
    if SHARD[1] > 1:
        targets = [t for i, t in enumerate(targets) if i % SHARD[1] == SHARD[0]]
    print(f"shard {SHARD}: targets {len(targets)}", flush=True)
    done = load_done()
    todo = [t for t in targets if done.get(t["video_id"], {}).get("status") not in ("ok", "dead")]
    print(f"pass1 todo: {len(todo)}", flush=True)
    if todo:
        do_pass(todo, attempt=1)
    done = load_done()
    retry = [t for t in targets if done.get(t["video_id"], {}).get("status") in ("bot", "error")]
    print(f"pass2 retry: {len(retry)}", flush=True)
    if retry:
        time.sleep(60)
        do_pass(retry, attempt=2)
    done = load_done()
    from collections import Counter
    c = Counter(done.get(t["video_id"], {}).get("status", "missing") for t in targets)
    print(f"shard {SHARD} FINAL", dict(c), flush=True)
    prog = PROGRESS if SHARD[1] == 1 else PROGRESS.with_name(f"rescue_progress_{SHARD[0]}.json")
    prog.write_text(json.dumps({"shard": SHARD, "finished": True, "counts": dict(c)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
