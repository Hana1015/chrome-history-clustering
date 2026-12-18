#!/usr/bin/env python3
"""FindAllMarkers-style cluster characterization.

For every cluster, find words significantly over-represented in that
cluster vs. all other clusters combined (one-vs-rest), the text analog
of Seurat's FindAllMarkers:

- Tokenize title + page title + body (first 2,000 chars) with Janome,
  keeping nouns (plus ASCII words); per-document presence (Bernoulli),
  cached to data/doc_terms.jsonl.
- For each cluster-term pair build the 2x2 table (in/out x has/lacks)
  and compute the log odds ratio with Haldane-Anscombe correction,
  its z-score (Woolf), pct_in / pct_out (Seurat's pct.1 / pct.2) and
  the log2 ratio of the two percentages.
- Keep terms with >=5 in-cluster docs, pct_in >= 1% and total
  document frequency >= 10; rank by z-score.

Outputs data/cluster_markers.json (top 30 per cluster) and
output/cluster_markers.md (top 12 per cluster).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
BODY_CAP = 2000
ASCII_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]{1,}")
STOP = {
    "こと", "もの", "ため", "さん", "よう", "これ", "それ", "ここ",
    "とき", "のち", "ページ", "サイト", "公式", "情報", "詳細",
}


def doc_terms(tok, rec: dict) -> list[str]:
    s = ((rec.get("title") or "") + " " + (rec.get("page_title") or "")
         + " " + (rec.get("text") or "")[:BODY_CAP])
    terms = set()
    for t in tok.tokenize(s):
        pos = t.part_of_speech.split(",")
        surf = t.surface
        if pos[0] == "名詞" and pos[1] not in ("数", "代名詞", "接尾",
                                               "非自立"):
            if len(surf) >= 2 and surf not in STOP:
                terms.add(surf)
        elif pos[0] in ("動詞", "形容詞") and len(t.base_form) >= 2:
            terms.add(t.base_form)
    for w in ASCII_RE.findall(s):
        if len(w) >= 3:
            terms.add(w.lower())
    return sorted(terms)


def main():
    from janome.tokenizer import Tokenizer

    points = {}
    for l in open(DATA / "points.jsonl", encoding="utf-8"):
        p = json.loads(l)
        points[p["url"]] = p["cluster"]
    labels = json.load(open(DATA / "cluster_labels.json", encoding="utf-8"))

    cache_path = DATA / "doc_terms.jsonl"
    cache = {}
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            d = json.loads(l)
            cache[d["url"]] = d["terms"]

    tok = Tokenizer()
    doc_terms_by_url = {}
    n_new = 0
    with open(cache_path, "a", encoding="utf-8") as cf:
        for i, l in enumerate(open(DATA / "texts.jsonl", encoding="utf-8")):
            rec = json.loads(l)
            url = rec["url"]
            if url not in points:
                continue
            if url in cache:
                doc_terms_by_url[url] = cache[url]
                continue
            terms = doc_terms(tok, rec)
            doc_terms_by_url[url] = terms
            cf.write(json.dumps({"url": url, "terms": terms},
                                ensure_ascii=False) + "\n")
            cf.flush()
            n_new += 1
            if n_new % 2000 == 0:
                print(f"tokenized {n_new} new docs", flush=True)
    print(f"docs: {len(doc_terms_by_url)} (new {n_new})", flush=True)

    total = len(doc_terms_by_url)
    cluster_sizes = Counter(points.values())
    df_total = Counter()
    df_in = defaultdict(Counter)  # cluster -> term -> docs
    for url, terms in doc_terms_by_url.items():
        c = points[url]
        for w in terms:
            df_total[w] += 1
            df_in[c][w] += 1

    markers = {}
    for c in sorted(cluster_sizes):
        n_in = cluster_sizes[c]
        n_out = total - n_in
        rows = []
        for w, a in df_in[c].items():
            df = df_total[w]
            if a < 5 or df < 10:
                continue
            pct_in = a / n_in
            if pct_in < 0.01:
                continue
            cw = df - a              # out, has
            b = n_in - a             # in, lacks
            d = n_out - cw           # out, lacks
            log_or = math.log(((a + 0.5) * (d + 0.5))
                              / ((b + 0.5) * (cw + 0.5)))
            se = math.sqrt(1 / (a + 0.5) + 1 / (b + 0.5)
                           + 1 / (cw + 0.5) + 1 / (d + 0.5))
            z = log_or / se
            pct_out = cw / n_out if n_out else 0.0
            rows.append({
                "term": w, "z": round(z, 1),
                "log_or": round(log_or, 2),
                "pct_in": round(pct_in, 3),
                "pct_out": round(pct_out, 4),
                "log2fc_pct": round(math.log2(
                    (pct_in + 1e-4) / (pct_out + 1e-4)), 2),
                "n_in": a, "df": df,
            })
        rows.sort(key=lambda r: -r["z"])
        markers[str(c)] = rows[:30]
        print(f"cluster {c}: {len(rows)} candidate terms", flush=True)

    with open(DATA / "cluster_markers.json", "w", encoding="utf-8") as f:
        json.dump(markers, f, ensure_ascii=False, indent=1)

    lines = ["# クラスタ別マーカー単語（FindAllMarkers方式）", "",
             "各クラスタについて、そのクラスタ内での出現率（pct_in）が"
             "他クラスタ全体での出現率（pct_out）より有意に高い単語を、"
             "オッズ比のzスコア順に並べたもの。", ""]
    for c in sorted(cluster_sizes, key=lambda k: int(k)):
        lab = labels.get(str(c), {})
        lines.append(f"## クラスタ {c}（{lab.get('label', '')}、"
                     f"{cluster_sizes[c]}件）")
        lines.append("")
        lines.append("| 単語 | z | logOR | pct_in | pct_out | log2FC |")
        lines.append("|---|---|---|---|---|---|")
        for r in markers[str(c)][:12]:
            lines.append(f"| {r['term']} | {r['z']} | {r['log_or']} "
                         f"| {r['pct_in']:.1%} | {r['pct_out']:.2%} "
                         f"| {r['log2fc_pct']} |")
        lines.append("")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "cluster_markers.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote data/cluster_markers.json and output/cluster_markers.md")


if __name__ == "__main__":
    sys.exit(main())
