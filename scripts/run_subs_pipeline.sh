#!/bin/bash
# Subtitle integration pipeline runner (2026-12-09).
# Stages are guarded by their output files, so a restart after a VM
# replacement resumes at the first unfinished stage. The embedding
# stage itself is chunk-resumable via data/subs_store/.
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
STATE="$ROOT/output/subs_integration_state.md"
LOG="$ROOT/output/subs_pipeline.log"
exec >>"$LOG" 2>&1

note() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $1" >>"$STATE"
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $1"
}

run_stage() {
  local name="$1" marker="$2" script="$3"
  if [ -f "$marker" ]; then
    note "stage $name: already done ($marker exists), skipping"
    return 0
  fi
  note "stage $name: starting ($script)"
  "$PY" "scripts/$script"
  local rc=$?
  if [ $rc -ne 0 ]; then
    note "stage $name: FAILED rc=$rc"
    exit $rc
  fi
  note "stage $name: done"
}

run_stage embed   "$ROOT/data/embeddings_subs.npy"          embed_subs.py
run_stage center  "$ROOT/data/embeddings_subs_centered.npy" center_subs.py
run_stage cluster "$ROOT/data/points_subs.jsonl"            cluster_subs.py
run_stage decode  "$ROOT/data/contrast_decode_subs.json"    decode_subs.py
run_stage labels  "$ROOT/data/ui_data_subs_space.json"      apply_subs_labels.py
run_stage subset  "$ROOT/data/points_subset_subs.jsonl"     cluster_subset_subs.py
run_stage sublabels "$ROOT/data/ui_data_subset_subs_space.json" labels_subset_subs.py

touch "$ROOT/output/subs_pipeline.done"
note "pipeline: ALL STAGES DONE"
