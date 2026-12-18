#!/usr/bin/env python3
"""Experiment (2026-12-11): Sudachi-cleaned inputs vs production.

Article method (zenn.dev/serio/articles/72721667e02efd):
neologdn.normalize -> Sudachi SplitMode.B -> drop Japanese stopwords
(stopwordsiso) and symbol set -> space-joined surfaces.

Applied to title and text fields only; prompt prefix, field labels,
channel and site are unchanged. Body is truncated to 4,000 chars
before cleaning (production effectively uses a 2,500-char input cap
and 256 model tokens); assembled input is capped at 2,500 chars
before embedding, same as embed_subs.py.

Same corpus/order as production *_subs build (36,587 rows).
Production files are never modified. Outputs:
- data/embeddings_sudachi.npy / data/embeddings_sudachi_centered.npy
- data/leiden_labels_sudachi.npy
- output/sudachi_experiment_report.md / .json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT / "scripts"))
from embed_texts import PROMPT, build_input  # noqa: E402
from feat_lib import cluster_pipeline, embed_inputs, silhouette6k  # noqa: E402

EXCLUDE = set("。、.,\n\r\t 　!?！:;「」()（）[]{}*/・|")


def make_cleaner():
    import neologdn
    from stopwordsiso import stopwords
    from sudachipy import dictionary
    from sudachipy import tokenizer as st

    tok = dictionary.Dictionary().tokenizer()
    mode = st.Tokenizer.SplitMode.B
    sw = stopwords("ja")

    def clean(text: str) -> str:
        return " ".join(
            m.surface()
            for m in tok.tokenize(neologdn.normalize(text), mode)
            if m.surface() not in sw
            and m.surface() not in EXCLUDE
            and m.surface().strip()
        )

    return clean


def load_records():
    urls = json.loads((DATA / "emb_urls_subs.json").read_text())
    records = {}
    for fn in ("texts.jsonl", "texts_plus.jsonl"):
        for l in open(DATA / fn, encoding="utf-8"):
            r = json.loads(l)
            records[r["url"]] = r
    yt_hist = {}
    yh = DATA / "youtube_history.jsonl"
    if yh.exists():
        for l in open(yh, encoding="utf-8"):
            e = json.loads(l)
            yt_hist[e["url"]] = e
    subs_input = {}
    for l in open(DATA / "subs_inputs.jsonl", encoding="utf-8"):
        o = json.loads(l)
        subs_input[o["new_row"]] = o["input"]
    return urls, records, yt_hist, subs_input


def raw_input(i, url, records, yt_hist, subs_input):
    if i in subs_input:
        return subs_input[i]
    return build_input(records[url], yt_hist)


def sudachi_input(i, url, records, yt_hist, subs_input, clean):
    raw = raw_input(i, url, records, yt_hist, subs_input)
    # Split assembled input into labelled fields and clean title/text.
    assert raw.startswith(PROMPT)
    rest = raw[len(PROMPT):]
    parts = []
    for seg in rest.split(" | "):
        if seg.startswith("title: "):
            parts.append("title: " + clean(seg[7:]))
        elif seg.startswith("text: "):
            parts.append("text: " + clean(seg[6:][:4000]))
        else:
            parts.append(seg)
    return (PROMPT + " | ".join(parts))[:2500]


def main():
    t0 = time.time()
    urls, records, yt_hist, subs_input = load_records()
    n = len(urls)
    print(f"corpus rows: {n}, subtitle rows: {len(subs_input)}", flush=True)

    # --- sanity: reconstructed raw inputs reproduce production vectors ---
    rng = np.random.default_rng(42)
    sample = sorted(rng.choice(n, size=200, replace=False).tolist())
    X_prod = np.load(DATA / "embeddings_subs.npy").astype(np.float32)
    emb_sample = embed_inputs(
        [raw_input(i, urls[i], records, yt_hist, subs_input)[:2500] for i in sample],
        DATA / "sudachi_verify_store")
    cos = (emb_sample * X_prod[sample]).sum(axis=1)
    print(f"reconstruction check: cosine mean {cos.mean():.4f} "
          f"min {cos.min():.4f} (200 sampled rows)", flush=True)

    # --- build Sudachi-cleaned inputs ---
    clean = make_cleaner()
    inputs = []
    for i, u in enumerate(urls):
        inputs.append(sudachi_input(i, u, records, yt_hist, subs_input, clean))
        if i % 5000 == 4999:
            print(f"cleaned {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    with open(DATA / "sudachi_inputs_sample.jsonl", "w", encoding="utf-8") as f:
        for i in sample[:20]:
            f.write(json.dumps({"row": i, "url": urls[i],
                                "raw": raw_input(i, urls[i], records, yt_hist, subs_input)[:600],
                                "sudachi": inputs[i][:600]}, ensure_ascii=False) + "\n")

    # --- embed, center, cluster (standard pipeline) ---
    X = embed_inputs(inputs, DATA / "sudachi_store")
    np.save(DATA / "embeddings_sudachi.npy", X)
    Xc = X - X.mean(axis=0, keepdims=True)
    Xc = (Xc / np.linalg.norm(Xc, axis=1, keepdims=True)).astype(np.float32)
    np.save(DATA / "embeddings_sudachi_centered.npy", Xc)

    labels, modularity, cnt = cluster_pipeline(Xc, res=0.3)
    np.save(DATA / "leiden_labels_sudachi.npy", labels)
    sil = silhouette6k(Xc, labels)
    print(f"sudachi: {cnt} clusters, modularity {modularity:.4f}, "
          f"silhouette {sil:.4f}", flush=True)

    # --- compare with production ---
    prod_labels = np.load(DATA / "leiden_labels_subs.npy")
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    ari = float(adjusted_rand_score(prod_labels, labels))
    nmi = float(normalized_mutual_info_score(prod_labels, labels))
    cos_all = (X * X_prod).sum(axis=1)
    sizes = sorted((int((labels == c).sum()) for c in set(labels.tolist())), reverse=True)
    prod_sizes = sorted((int((prod_labels == c).sum())
                         for c in set(prod_labels.tolist())), reverse=True)

    titles = {}
    for l in open(DATA / "points_subs.jsonl", encoding="utf-8"):
        p = json.loads(l)
        titles[p["url"]] = p.get("title") or ""
    examples = {}
    for c in sorted(set(labels.tolist()), key=lambda c: -(labels == c).sum())[:12]:
        idx = np.where(labels == c)[0][:8]
        examples[str(c)] = [titles[urls[i]][:70] for i in idx]

    report = {
        "docs": n,
        "reconstruction_cosine_mean": round(float(cos.mean()), 4),
        "reconstruction_cosine_min": round(float(cos.min()), 4),
        "production": {"clusters": 36, "modularity": 0.8724,
                       "silhouette_6k_cosine": 0.0090, "sizes_top10": prod_sizes[:10]},
        "sudachi": {"clusters": cnt, "modularity": round(modularity, 4),
                    "silhouette_6k_cosine": round(sil, 4), "sizes_top10": sizes[:10]},
        "ari_vs_production": round(ari, 4),
        "nmi_vs_production": round(nmi, 4),
        "embedding_cosine_vs_production_mean": round(float(cos_all.mean()), 4),
        "embedding_cosine_vs_production_median": round(float(np.median(cos_all)), 4),
        "elapsed_sec": round(time.time() - t0),
        "top_cluster_examples": examples,
    }
    (OUT / "sudachi_experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    md = [
        "# Sudachiクリーニング比較実験（2026-12-11）",
        "",
        "記事（zenn.dev/serio/articles/72721667e02efd）の方式: neologdn正規化 → "
        "Sudachi SplitMode.B → 日本語ストップワード・記号除去 → 空白結合。"
        "title/textフィールドのみに適用し、プロンプト・channel・siteは現行通り。"
        "コーパス・順序・中心化・クラスタリング（PCA20→kNN20→SNN→Leiden res0.3）は本番と同一。",
        "",
        f"- 再構成チェック（生入力200件の再埋め込みと本番ベクトルのcosine）: "
        f"平均 {report['reconstruction_cosine_mean']} / 最小 {report['reconstruction_cosine_min']}",
        f"- 本番: 36クラスタ / modularity 0.8724 / silhouette {0.0090}",
        f"- Sudachi: {cnt}クラスタ / modularity {modularity:.4f} / silhouette {sil:.4f}",
        f"- 本番ラベルとの一致: ARI {ari:.4f} / NMI {nmi:.4f}",
        f"- 埋め込みcosine（本番比）: 平均 {cos_all.mean():.4f} / 中央値 {np.median(cos_all):.4f}",
        f"- 上位クラスタ規模 本番: {prod_sizes[:10]}",
        f"- 上位クラスタ規模 Sudachi: {sizes[:10]}",
        "",
        "## Sudachi上位クラスタの例（各先頭8件のタイトル）",
    ]
    for c, ts in examples.items():
        md.append(f"\n### cluster {c}（{(labels == int(c)).sum()}件）")
        md += [f"- {t}" for t in ts]
    (OUT / "sudachi_experiment_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("DONE", json.dumps({k: v for k, v in report.items()
                              if k != "top_cluster_examples"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
