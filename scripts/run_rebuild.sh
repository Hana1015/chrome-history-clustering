#!/bin/bash
# Wait for the refetch to finish, then rebuild: merge -> re-embed the
# changed records -> invalidate PCA/UMAP/labels caches -> re-cluster.
# Safe to relaunch: every stage is resumable or idempotent.
cd "$(dirname "$0")/.."
while ! grep -q '^DONE ' data/refetch.log 2>/dev/null; do sleep 60; done
echo "=== merge $(date) ==="
.venv/bin/python scripts/merge_refetch.py || exit 1
echo "=== embed_patch $(date) ==="
.venv/bin/python scripts/embed_patch.py || exit 1
rm -f data/pca50.npy data/umap_xy.npy data/umap_xy_nn30.npy \
      data/umap_xy_nn50.npy data/leiden_labels.npy data/louvain_labels.npy
echo "=== cluster $(date) ==="
.venv/bin/python scripts/cluster.py || exit 1
echo "REBUILD DONE $(date)"
