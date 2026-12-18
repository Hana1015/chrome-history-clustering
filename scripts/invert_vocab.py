#!/usr/bin/env python3
"""Decode cluster centroids against EmbeddingGemma-2's OWN vocabulary.

Every token in the model's tokenizer vocabulary (262,144 pieces,
excluding special <...> tokens and pieces that decode to nothing) is
passed through the encoder as a standalone input [BOS, token, EOS],
giving each vocabulary token a vector in the same 768-dim sentence
embedding space as the documents. Each cluster's centroid (and its
distinct direction, centroid minus the global centroid) is then
decoded by ranking all vocabulary tokens by cosine similarity.

This is a model-internal inverse transform: the candidate words come
from the model itself, not from the corpus.

Token embeddings are cached in data/vocab_store/ (resumable).
Outputs data/cluster_vocab_inversion.json and
output/cluster_vocab_inversion.md.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from invert_centroids import load_targets

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
STORE = DATA / "vocab_store"
MODEL = ROOT / "model2" / "onnx" / "model_q4.onnx"
TOK = ROOT / "model2" / "tokenizer.json"
BATCH = 512
CHUNK = 4096
TOPK = 30
BOS, EOS = 2, 1


def candidate_ids(tok) -> list[int]:
    ids = []
    for tid in range(tok.get_vocab_size()):
        piece = tok.id_to_token(tid)
        if piece is None or piece.startswith("<"):
            continue
        if not tok.decode([tid]).strip():
            continue
        ids.append(tid)
    return ids


def embed_candidates(tok, cand: list[int]) -> tuple[list[int], np.ndarray]:
    STORE.mkdir(parents=True, exist_ok=True)
    done_ids: list[int] = []
    done_embs = []
    for f in sorted(STORE.glob("chunk_*.json")):
        done_ids.extend(json.load(open(f, encoding="utf-8")))
        done_embs.append(np.load(f.with_suffix(".npy")))
    done_set = set(done_ids)
    todo = [t for t in cand if t not in done_set]
    print(f"candidates: {len(cand)}, embedded: {len(done_ids)}, "
          f"todo: {len(todo)}", flush=True)
    if todo:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(MODEL), so,
                                    providers=["CPUExecutionProvider"])
        empty = np.zeros((0, 512), dtype=np.float32)

        def embed_batch(tids):
            ids = np.array([[BOS, t, EOS] for t in tids], dtype=np.int64)
            mask = np.ones_like(ids)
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
            embs = [embed_batch(part[b:b + BATCH])
                    for b in range(0, len(part), BATCH)]
            arr = np.concatenate(embs).astype(np.float16)
            gi = next_chunk + ci // CHUNK
            np.save(STORE / f"chunk_{gi:04d}.npy", arr)
            with open(STORE / f"chunk_{gi:04d}.json", "w",
                      encoding="utf-8") as f:
                json.dump(part, f)
            done_ids.extend(part)
            done_embs.append(arr)
            done_n = ci + len(part)
            print(f"vocab chunk {ci // CHUNK + 1}: {done_n}/{len(todo)} "
                  f"({done_n / (time.time() - t0):.0f} tok/s)", flush=True)
    W = np.concatenate(done_embs).astype(np.float32)
    return done_ids, W


def main():
    tok = Tokenizer.from_file(str(TOK))
    targets = load_targets()
    cand = candidate_ids(tok)
    ids, W = embed_candidates(tok, cand)
    pos = {t: i for i, t in enumerate(ids)}
    Wc = np.stack([W[pos[t]] for t in cand])
    labels = json.load(open(DATA / "cluster_labels.json", encoding="utf-8"))

    result = {}
    for c, t in targets.items():
        entry = {"size": t["size"]}
        for kind in ("centroid", "distinct"):
            sims = Wc @ t[kind].astype(np.float32)
            top = np.argsort(-sims)[:TOPK]
            entry[kind] = [{
                "token_id": cand[i],
                "piece": tok.id_to_token(cand[i]),
                "text": tok.decode([cand[i]]).strip(),
                "sim": round(float(sims[i]), 3),
            } for i in top]
        result[str(c)] = entry
        print(f"cluster {c} done", flush=True)

    with open(DATA / "cluster_vocab_inversion.json", "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    lines = ["# クラスタ重心の語彙逆変換（EmbeddingGemma-2の語彙から）", "",
             "EmbeddingGemma-2のトークナイザ語彙（特殊トークンを除く"
             "全ピース）を [BOS, token, EOS] の単独入力としてエンコーダに"
             "通し、文書と同じ768次元空間での各トークンのベクトルを得た。"
             "各クラスタの重心と、全体平均を引いた特徴方向について、"
             "コサイン類似度の高いトークンを並べたもの。候補はコーパス"
             "ではなくモデル自身の語彙。", ""]
    for c in sorted(targets, key=lambda k: int(k)):
        lab = labels.get(str(c), {})
        e = result[str(c)]
        lines.append(f"## クラスタ {c}（{lab.get('label', '')}、"
                     f"{e['size']}件）")
        lines.append("")
        lines.append("- 重心に近い語彙: "
                     + "、".join(f"{r['text']} ({r['sim']})"
                                 for r in e["centroid"][:15]))
        lines.append("- 特徴方向に近い語彙: "
                     + "、".join(f"{r['text']} ({r['sim']})"
                                 for r in e["distinct"][:15]))
        lines.append("")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "cluster_vocab_inversion.md", "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("VOCAB INVERSION DONE", flush=True)


if __name__ == "__main__":
    main()
