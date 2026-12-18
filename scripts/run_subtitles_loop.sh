#!/bin/bash
# Continuous YouTube subtitle fetch loop. Run it directly, or wrap it
# in a systemd service / cron job of your own.
set -u
cd "$(dirname "$0")/.."

# If a fetch started elsewhere (e.g. a cron run) is still going, wait for it
# so two fetchers never write the index at the same time.
while pgrep -f "fetch_subtitles_ytdlp.py" >/dev/null 2>&1; do
  sleep 15
done

while true; do
  if [ -f output/ytdlp_subtitles.done ]; then
    echo "$(date '+%F %T') all targets final; exiting" >> output/ytdlp_subtitles_service.log
    exit 0
  fi
  python3 scripts/fetch_subtitles_ytdlp.py --budget-seconds 1700 --workers 3 --sleep 1.0 >> output/ytdlp_subtitles_service.log 2>&1
  # Completion check: mark done when every target has a final status.
  python3 - <<'PYEOF' >> output/ytdlp_subtitles_service.log 2>&1
import json
from pathlib import Path
targets = [json.loads(l) for l in open('data/subtitle_targets.jsonl') if l.strip()]
index = {}
for l in open('data/subtitles_index.jsonl'):
    if l.strip():
        r = json.loads(l)
        index[r['video_id']] = r
FINAL = {'ok', 'no_subs', 'dead'}
remaining = [t['video_id'] for t in targets
             if index.get(t['video_id'], {}).get('status') not in FINAL]
print(f'completion check: remaining={len(remaining)} / total={len(targets)}')
if not remaining:
    Path('output/ytdlp_subtitles.done').write_text('done\n')
PYEOF
  sleep 60
done
