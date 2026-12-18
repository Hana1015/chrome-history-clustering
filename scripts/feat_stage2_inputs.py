"""Feature experiments, stage 2: input-side variants of build_input,
re-embedded over the full plus corpus (37,885 docs).

Variants (one hypothesis each):
- nosite:   drop the `site:` field (domain may cluster by site, not topic)
- title2:   repeat the `title:` field (title emphasis)
- noprefix: drop the constant task prompt prefix
- nobody:   drop the `text:` body field (fetched text may be noise)

The record set is rebuilt in emb_urls_plus.json order from
texts.jsonl + texts_rescued.jsonl (override) + texts_plus.jsonl.
The replica builder is asserted equal to embed_texts.build_input on
a sample before any variant runs. Each variant is chunk-cached
under data/feat_store/<variant>/, its embeddings saved to
data/embeddings_feat_<variant>.npy, then clustered + scored.
Results are appended progressively to output/feat_stage2_report.json.
"""

import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_texts import PROMPT, build_input  # noqa: E402
from feat_lib import DATA, cluster_pipeline, embed_inputs, silhouette6k  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "output"
REPORT = OUT / "feat_stage2_report.json"


def build_variant(r, yt_hist, *, no_site=False, title2=False, no_prefix=False, no_body=False):
    page_title = (r.get("page_title") or "").strip()
    hist_title = (r.get("title") or "").strip()
    titles = []
    for t in (page_title, hist_title):
        if t.endswith(" - YouTube"):
            t = t[: -len(" - YouTube")].strip()
        if t and t not in titles:
            titles.append(t)
    parts = []
    if titles:
        parts.append("title: " + " / ".join(titles))
        if title2:
            parts.append("title: " + " / ".join(titles))
    channel = (r.get("channel") or "").strip()
    if not channel and r["url"] in yt_hist:
        channel = (yt_hist[r["url"]].get("channel") or "").strip()
    if channel:
        parts.append("channel: " + channel)
    if r.get("domain") and not no_site:
        parts.append("site: " + r["domain"])
    body = (r.get("text") or "").strip()
    if r.get("source") == "youtube" and r.get("status") == "metadata":
        body = ""
    if body and not no_body:
        parts.append("text: " + body)
    joined = " | ".join(parts)
    return joined if no_prefix else PROMPT + joined


VARIANTS = {
    "nosite": {"no_site": True},
    "title2": {"title2": True},
    "noprefix": {"no_prefix": True},
    "nobody": {"no_body": True},
}


def main() -> None:
    urls = json.loads((DATA / "emb_urls_plus.json").read_text())
    records = {}
    for fn in ("texts.jsonl", "texts_rescued.jsonl", "texts_plus.jsonl"):
        p = DATA / fn
        if p.exists():
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                records[r["url"]] = r
    missing = [u for u in urls if u not in records]
    assert not missing, f"{len(missing)} urls without records, e.g. {missing[:3]}"
    recs = [records[u] for u in urls]
    print(f"records aligned: {len(recs)}", flush=True)

    yt_hist = {}
    for l in open(DATA / "youtube_history.jsonl", encoding="utf-8"):
        e = json.loads(l)
        yt_hist[e["url"]] = e

    for r in recs[:300]:
        assert build_variant(r, yt_hist) == build_input(r, yt_hist), r["url"]
    print("replica builder matches embed_texts.build_input on 300 samples", flush=True)

    report = {}
    if REPORT.exists():
        report = json.loads(REPORT.read_text())
    for name, flags in VARIANTS.items():
        if name in report:
            print(f"{name}: already scored, skip", flush=True)
            continue
        print(f"=== variant {name} ===", flush=True)
        inputs = [build_variant(r, yt_hist, **flags) for r in recs]
        X = embed_inputs(inputs, DATA / "feat_store" / name)
        np.save(DATA / f"embeddings_feat_{name}.npy", X)
        labels, mod, cnt = cluster_pipeline(X)
        sil = silhouette6k(X, labels)
        report[name] = {"silhouette": round(sil, 4), "clusters": cnt,
                        "modularity": round(mod, 4)}
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"{name}: silhouette {sil:.4f}, clusters {cnt}, modularity {mod:.4f}", flush=True)
    print("STAGE2 DONE", flush=True)


if __name__ == "__main__":
    main()
