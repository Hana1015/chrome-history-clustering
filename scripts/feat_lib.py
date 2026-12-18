"""Shared helpers for the feature-engineering experiments:
the v3/rescue clustering pipeline (PCA20 -> kNN20 -> SNN prune 1/15
-> Leiden) and the project silhouette protocol (cosine, fixed
6,000-point sample, seed 42), plus a chunk-cached embedder.
"""

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def cluster_pipeline(X, res=0.3):
    import igraph as ig
    import leidenalg
    from scipy import sparse
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    Xp = PCA(n_components=20, random_state=42).fit_transform(X)
    k = 20
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    idx = nn.fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (rows, idx.ravel())), shape=(n, n))
    S = (A @ A.T).tocoo()
    keep = S.row < S.col
    r, c, s = S.row[keep], S.col[keep], S.data[keep]
    w = s / (2 * k - s)
    m = w >= 1 / 15
    g = ig.Graph(n=n, edges=list(zip(r[m].tolist(), c[m].tolist())), edge_attrs={"weight": w[m].tolist()})
    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=res, seed=42)
    labels = np.array(part.membership)
    return labels, float(part.modularity), len(set(labels.tolist()))


def silhouette6k(X, labels):
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(42)
    n = len(labels)
    sample_idx = rng.choice(n, size=min(6000, n), replace=False)
    return float(silhouette_score(
        np.asarray(X, dtype=np.float32)[sample_idx], labels[sample_idx], metric="cosine"))


def embed_inputs(inputs, store: Path):
    """Embed a list of input strings with the project model.
    Chunk-cached under `store` (chunk = 512 docs in length-sorted
    order, meta = corpus indices), so restarts resume."""
    import sys

    import onnxruntime as ort
    from tokenizers import Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from embed_texts import BATCH, CHUNK, MODEL, TOK

    store.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK))
    tok.enable_truncation(max_length=256)
    encs = tok.encode_batch(inputs)
    order = sorted(range(len(inputs)), key=lambda i: len(encs[i].ids))
    del encs

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"], sess_options=so)
    empty = np.zeros((0, 512), dtype=np.float32)

    def embed_batch(texts):
        enc = tok.encode_batch(texts)
        maxlen = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), maxlen), dtype=np.int64)
        mask = np.zeros((len(enc), maxlen), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.attention_mask)] = e.attention_mask
        out = sess.run(
            ["sentence_embedding"],
            {"input_ids": ids, "attention_mask": mask,
             "image_features": empty, "video_features": empty, "audio_features": empty},
        )[0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    result = {}
    n_chunks = (len(order) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for ci in range(n_chunks):
        idxs = order[ci * CHUNK:(ci + 1) * CHUNK]
        cache = store / f"chunk_{ci:04d}.npy"
        meta_f = store / f"chunk_{ci:04d}.json"
        if cache.exists() and meta_f.exists() and json.loads(meta_f.read_text()) == idxs:
            arr = np.load(cache)
        else:
            parts = []
            for b in range(0, len(idxs), BATCH):
                bidx = idxs[b:b + BATCH]
                parts.append(embed_batch([inputs[i] for i in bidx]))
            arr = np.concatenate(parts).astype(np.float32)
            np.save(cache, arr)
            meta_f.write_text(json.dumps(idxs))
        for j, i in enumerate(idxs):
            result[i] = arr[j]
        if ci % 10 == 0 or ci == n_chunks - 1:
            print(f"  embed chunk {ci + 1}/{n_chunks} "
                  f"({len(result) / max(time.time() - t0, 1):.1f} docs/s)", flush=True)
    return np.stack([result[i] for i in range(len(inputs))]).astype(np.float32)
