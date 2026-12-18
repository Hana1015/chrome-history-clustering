"""Build data/embeddings_subs_centered.npy from data/embeddings_subs.npy
by centering (subtract the corpus mean, then L2-renormalize) -- the
same transform as center_embeddings.py, applied to the subtitle-
integrated matrix. Row order matches data/emb_urls_subs.json.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def renorm(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    X = np.load(DATA / "embeddings_subs.npy").astype(np.float32)
    mean = X.mean(axis=0, keepdims=True)
    Xc = renorm(X - mean)
    np.save(DATA / "embeddings_subs_centered.npy", Xc)
    norms = np.linalg.norm(Xc, axis=1)
    print(f"wrote embeddings_subs_centered.npy: {Xc.shape}, dtype {Xc.dtype}")
    print(f"row norms: min {norms.min():.6f}, max {norms.max():.6f}")


if __name__ == "__main__":
    main()
