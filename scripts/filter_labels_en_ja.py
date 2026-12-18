"""Filter cluster label tokens to English / Japanese only.

Keeps a token iff every character is in an allowed set (Latin letters,
digits, hiragana, katakana, kanji, fullwidth alphanumerics, and light
intra-word punctuation) and it contains at least one letter/kana/kanji.
This drops other scripts (Arabic, Bengali, Devanagari, Malayalam,
Hangul, Cyrillic, ...), emoji, and symbol/markup fragments.
Backfills from the top-25 contrast list so terms stay at up to 15.
"""

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

ALLOWED = re.compile(
    r"^[A-Za-z0-9\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A"
    r"'\-\.\u30FB]+$"
)
HAS_WORD = re.compile(
    r"[A-Za-z\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9D"
    r"\u4E00-\u9FFF\u3400-\u4DBF\uFF21-\uFF3A\uFF41-\uFF5A]"
)


def keep(tok: str) -> bool:
    return bool(ALLOWED.match(tok)) and bool(HAS_WORD.search(tok))


def main():
    contrast = json.loads((DATA / "contrast_decode.json").read_text())
    labels = json.loads((DATA / "cluster_labels.json").read_text())
    dropped_total = 0
    for cid, entry in labels.items():
        toks = [t["token"].strip() for t in contrast[cid]]
        kept = [t for t in toks if t and keep(t)]
        dropped_total += len([t for t in toks if t]) - len(kept)
        entry["terms"] = kept[:15]
        if cid != "6":
            entry["label"] = " ・ ".join(kept[:5])
        if len(kept) < 5:
            print(f"cluster {cid}: only {len(kept)} tokens survive -> {kept}")
    (DATA / "cluster_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1))
    print("dropped tokens (of top-25 lists):", dropped_total)
    for cid in ("1", "2", "3", "6", "8", "51", "71"):
        print(cid, "->", labels[cid]["label"], "| terms:", len(labels[cid]["terms"]))


if __name__ == "__main__":
    main()
