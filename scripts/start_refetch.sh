#!/bin/bash
# (Re)launch the refetch in the background and record its PID.
cd "$(dirname "$0")/.."
nohup .venv/bin/python scripts/refetch_failed.py >> data/refetch.log 2>&1 &
echo $! > data/refetch.pid
echo "refetch pid: $(cat data/refetch.pid)"
