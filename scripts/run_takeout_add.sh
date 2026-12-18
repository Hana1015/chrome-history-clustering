#!/bin/bash
# Takeout addition pipeline: embed 298 new videos -> re-cluster overall
# -> labels -> re-derive subset -> subset labels. Stops at first failure.
cd ~/workspace/Programming_note/chrome-history-clustering || exit 1
for s in embed_plus_patch cluster_plus decode_plus apply_plus_labels cluster_subset_plus labels_subset_plus; do
  echo "=== $s $(date '+%H:%M:%S') ==="
  .venv/bin/python "scripts/$s.py" || { echo "FAILED: $s"; exit 1; }
done
echo "=== reports ==="
cat output/plus_embed_report.json
cat output/plus_recluster_report.json
.venv/bin/python -c "import json; r=json.load(open('output/subcluster_plus_report.json')); print({k: r[k] for k in ('source_clusters_plus_overall','docs','clusters','modularity','umap_label_consistency')})"
echo ALLPIPELINE_DONE
