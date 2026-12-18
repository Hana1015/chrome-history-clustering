#!/bin/bash
# Improvement loop: waits for the v2 re-clustering pipeline to finish
# (embeddings_v2.npy is produced by its stage 2), then runs the loop.
cd ~/workspace/Programming_note/chrome-history-clustering || exit 1
rm -f output/improve.done output/improve.failed
for i in $(seq 1 60); do
  if [ -f output/recluster.done ] || [ -f output/recluster.failed ]; then break; fi
  sleep 60
done
echo "=== improve loop start $(date -Iseconds)" >> output/improve.log
.venv/bin/python scripts/improve_loop.py >> output/improve.log 2>&1 || { echo "improve_loop" > output/improve.failed; exit 1; }
echo "done $(date -Iseconds)" > output/improve.done
