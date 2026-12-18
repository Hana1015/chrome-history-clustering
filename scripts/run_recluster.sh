#!/bin/bash
# Re-clustering pipeline v2: fetch tweets -> re-embed -> re-cluster.
# Writes output/recluster.done or output/recluster.failed at the end.
cd ~/workspace/Programming_note/chrome-history-clustering || exit 1
rm -f output/recluster.done output/recluster.failed
echo "=== stage 1: fetch tweets $(date -Iseconds)" >> output/recluster.log
.venv/bin/python scripts/fetch_tweets.py >> output/recluster.log 2>&1 || { echo "stage1 fetch_tweets" > output/recluster.failed; exit 1; }
echo "=== stage 2: re-embed $(date -Iseconds)" >> output/recluster.log
.venv/bin/python scripts/embed_tweets_patch.py >> output/recluster.log 2>&1 || { echo "stage2 embed_tweets_patch" > output/recluster.failed; exit 1; }
echo "=== stage 3: re-cluster $(date -Iseconds)" >> output/recluster.log
.venv/bin/python scripts/cluster_v2.py >> output/recluster.log 2>&1 || { echo "stage3 cluster_v2" > output/recluster.failed; exit 1; }
echo "all stages complete $(date -Iseconds)" > output/recluster.done
