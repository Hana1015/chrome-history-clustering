#!/bin/bash
# Feature-engineering experiments: stage 1 (vector transforms) ->
# stage 2 (input variants, full re-embed). Writes
# output/feature_opt.done / output/feature_opt.failed markers and a
# combined summary at output/feature_opt_report.md. Resumable: both
# stages skip work already present in their report jsons / caches.
cd ~/workspace/Programming_note/chrome-history-clustering || exit 1
rm -f output/feature_opt.done output/feature_opt.failed

echo "=== stage1 transforms $(date '+%H:%M:%S') ==="
.venv/bin/python scripts/feat_stage1_transforms.py || { echo "stage1" > output/feature_opt.failed; exit 1; }

echo "=== stage2 inputs $(date '+%H:%M:%S') ==="
.venv/bin/python scripts/feat_stage2_inputs.py || { echo "stage2" > output/feature_opt.failed; exit 1; }

.venv/bin/python - <<'EOF'
import json
from pathlib import Path

OUT = Path("output")
lines = ["# 特徴量エンジニアリング実験結果（plusコーパス 37,885件）", ""]
lines.append("評価: プロジェクト標準プロトコル（cosine silhouette, 固定6,000点サンプル, seed 42）＋ 標準パイプライン（PCA20・kNN20・SNN・Leiden res 0.3）の modularity / クラスタ数。")
lines.append("")
for stage, fn in (("Stage 1: ベクトル側変換（再埋め込みなし）", "feat_stage1_report.json"),
                  ("Stage 2: 入力側バリアント（全件再埋め込み）", "feat_stage2_report.json")):
    p = OUT / fn
    if not p.exists():
        continue
    rep = json.loads(p.read_text())
    lines.append(f"## {stage}")
    lines.append("")
    lines.append("| variant | silhouette | clusters | modularity |")
    lines.append("|---|---|---|---|")
    for k, v in rep.items():
        lines.append(f"| {k} | {v['silhouette']} | {v['clusters']} | {v['modularity']} |")
    lines.append("")
(OUT / "feature_opt_report.md").write_text("\n".join(lines), encoding="utf-8")
print("summary written")
EOF
date -Iseconds > output/feature_opt.done
echo FEATURE_OPT_DONE
