#!/usr/bin/env python3
"""Decode cluster centroids back into words through EmbeddingGemma-2
(an embedding inversion, instead of corpus statistics).

For each cluster, take its centroid in the 768-dim embedding space
(and also the centroid minus the global centroid, i.e. the direction
that distinguishes the cluster). Embed a candidate vocabulary of
single words with the same model and prompt prefix used for the
documents, and rank the words by cosine similarity to each target
vector: the words the model itself places nearest to the cluster's
position are its decoded characterization.

Candidate vocabulary: terms from the Janome tokenization cache
(data/doc_terms.jsonl) with document frequency >= 5 there.
Word embeddings are cached in data/word_store/ (resumable).

Outputs data/cluster_inversion.json and output/cluster_inversion.md.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
STORE = DATA / "word_store"
MODEL = ROOT / "model2" / "onnx" / "model_q4.onnx"
TOK = ROOT / "model2" / "tokenizer.json"
PROMPT = "task: clustering | query: "
BATCH = 64
CHUNK = 1024
MIN_DF = 5
TOPK = 25


def load_targets() -> dict:
    X = np.load(DATA / "embeddings_full.npy")
    urls = json.load(open(DATA / "emb_urls.json", encoding="utf-8"))
    cluster_of = {}
    for l in open(DATA / "points.jsonl", encoding="utf-8"):
        p = json.loads(l)
        cluster_of[p["url"]] = p["cluster"]
    sums = {}
    counts = Counter()
    for row, url in zip(X, urls):
        c = cluster_of[url]
        if c not in sums:
            sums[c] = np.zeros(X.shape[1], dtype=np.float64)
        sums[c] += row
        counts[c] += 1
    global_mean = X.mean(axis=0)
    global_mean /= np.linalg.norm(global_mean)
    targets = {}
    for c in sorted(sums):
        centroid = sums[c] / counts[c]
        centroid /= np.linalg.norm(centroid)
        distinct = centroid - global_mean
        distinct /= np.linalg.norm(distinct)
        targets[c] = {"centroid": centroid, "distinct": distinct,
                      "size": counts[c]}
    return targets


def load_vocab() -> list[str]:
    df = Counter()
    for l in open(DATA / "doc_terms.jsonl", encoding="utf-8"):
        d = json.loads(l)
        for w in set(d["terms"]):
            df[w] += 1
    vocab = [w for w, n in df.most_common() if n >= MIN_DF]
    print(f"vocab: {len(vocab)} words (df>={MIN_DF})", flush=True)
    return vocab


def embed_vocab(vocab: list[str]) -> np.ndarray:
    STORE.mkdir(parents=True, exist_ok=True)
    done_words = []
    done_embs = []
    for f in sorted(STORE.glob("chunk_*.json")):
        done_words.extend(json.load(open(f, encoding="utf-8")))
        done_embs.append(np.load(f.with_suffix(".npy")))
    done_set = set(done_words)
    todo = [w for w in vocab if w not in done_set]
    print(f"words embedded: {len(done_words)}, todo: {len(todo)}",
          flush=True)
    if todo:
        tok = Tokenizer.from_file(str(TOK))
        tok.enable_truncation(max_length=64)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(MODEL), so,
                                    providers=["CPUExecutionProvider"])
        empty = np.zeros((0, 512), dtype=np.float32)

        def embed_batch(texts):
            enc = tok.encode_batch(texts)
            maxlen = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), maxlen), dtype=np.int64)
            mask = np.zeros((len(enc), maxlen), dtype=np.int64)
            for i, e in enumerate(enc):
                ids[i, :len(e.ids)] = e.ids
                mask[i, :len(e.attention_mask)] = e.attention_mask
            out = sess.run(["sentence_embedding"],
                           {"input_ids": ids, "attention_mask": mask,
                            "image_features": empty,
                            "video_features": empty,
                            "audio_features": empty})[0]
            return out / np.linalg.norm(out, axis=1, keepdims=True)

        next_chunk = len(done_embs)
        t0 = time.time()
        for ci in range(0, len(todo), CHUNK):
            part = todo[ci:ci + CHUNK]
            embs = []
            for b in range(0, len(part), BATCH):
                embs.append(embed_batch(
                    [PROMPT + w for w in part[b:b + BATCH]]))
            arr = np.concatenate(embs).astype(np.float32)
            gi = next_chunk + ci // CHUNK
            np.save(STORE / f"chunk_{gi:04d}.npy", arr)
            with open(STORE / f"chunk_{gi:04d}.json", "w",
                      encoding="utf-8") as f:
                json.dump(part, f, ensure_ascii=False)
            done_words.extend(part)
            done_embs.append(arr)
            rate = (ci + len(part)) / (time.time() - t0)
            print(f"word chunk {ci // CHUNK + 1}: "
                  f"{ci + len(part)}/{len(todo)} ({rate:.1f} words/s)",
                  flush=True)
    W = np.concatenate(done_embs) if done_embs else \
        np.zeros((0, 768), dtype=np.float32)
    return done_words, W


def main():
    targets = load_targets()
    vocab = load_vocab()
    words, W = embed_vocab(vocab)
    word_index = {w: i for i, w in enumerate(words)}
    Wv = np.stack([W[word_index[w]] for w in vocab]) \
        if len(words) != len(vocab) else W
    labels = json.load(open(DATA / "cluster_labels.json", encoding="utf-8"))

    result = {}
    for c, t in targets.items():
        entry = {"size": t["size"]}
        for kind in ("centroid", "distinct"):
            sims = Wv @ t[kind].astype(np.float32)
            top = np.argsort(-sims)[:TOPK]
            entry[kind] = [{"word": vocab[i], "sim": round(float(sims[i]), 3)}
                           for i in top]
        result[str(c)] = entry
        print(f"cluster {c} done", flush=True)

    with open(DATA / "cluster_inversion.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    lines = ["# クラスタ重心のGemma逆変換（埋め込み反転）", "",
             "各クラスタの重心ベクトル（768次元）と、全体平均を引いた"
             "「そのクラスタを特徴づける方向」ベクトルについて、"
             "候補単語をEmbeddingGemma-2で埋め込み、コサイン類似度が"
             "最も高い単語を並べたもの。統計ではなくモデル自身の"
             "埋め込み空間での逆変換。", ""]
    for c in sorted(targets, key=lambda k: int(k)):
        lab = labels.get(str(c), {})
        e = result[str(c)]
        lines.append(f"## クラスタ {c}（{lab.get('label', '')}、"
                     f"{e['size']}件）")
        lines.append("")
        lines.append("- 重心に近い単語: "
                     + "、".join(f"{r['word']} ({r['sim']})"
                                 for r in e["centroid"][:15]))
        lines.append("- 特徴方向に近い単語: "
                     + "、".join(f"{r['word']} ({r['sim']})"
                                 for r in e["distinct"][:15]))
        lines.append("")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "cluster_inversion.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("INVERSION DONE", flush=True)


if __name__ == "__main__":
    main()
