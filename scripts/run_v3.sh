#!/bin/bash
# v3 pipeline: fetch tweets via syndication API -> re-embed -> re-cluster
# (PCA20, ~30 clusters) -> silhouette score. Markers: output/v3.done /
# output/v3.failed.
cd ~/workspace/Programming_note/chrome-history-clustering || exit 1
rm -f output/v3.done output/v3.failed
cp -n data/leiden_labels_v2.npy data/labels_v2_pre_tweets.npy 2>/dev/null
echo "=== stage 1: fetch tweets (syndication) $(date -Iseconds)" >> output/v3.log
.venv/bin/python scripts/fetch_tweets_syn.py >> output/v3.log 2>&1 || { echo "stage1 fetch_tweets_syn" > output/v3.failed; exit 1; }
echo "=== stage 2: re-embed $(date -Iseconds)" >> output/v3.log
.venv/bin/python scripts/embed_tweets_patch.py >> output/v3.log 2>&1 || { echo "stage2 embed_tweets_patch" > output/v3.failed; exit 1; }
echo "=== stage 3: re-cluster $(date -Iseconds)" >> output/v3.log
.venv/bin/python scripts/cluster_v2.py >> output/v3.log 2>&1 || { echo "stage3 cluster_v2" > output/v3.failed; exit 1; }
echo "=== stage 4: score $(date -Iseconds)" >> output/v3.log
.venv/bin/python scripts/score_v3.py >> output/v3.log 2>&1 || { echo "stage4 score_v3" > output/v3.failed; exit 1; }
echo "all stages complete $(date -Iseconds)" > output/v3.done
