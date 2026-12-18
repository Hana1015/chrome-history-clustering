"""Build data/embeddings_centered.npy from data/embeddings_plus.npy
by applying the winning Stage 1 feature transform: centering
(subtract the corpus mean, then L2-renormalize). The transform is
copied verbatim from scripts/feat_stage1_transforms.py (variant
"center": silhouette 0.0317 vs production baseline 0.0223,
40 clusters, modularity 0.8857). Row order matches
data/emb_urls_plus.json.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def renorm(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    X = np.load(DATA / "embeddings_plus.npy").astype(np.float32)
    mean = X.mean(axis=0, keepdims=True)
    Xc = renorm(X - mean)
    np.save(DATA / "embeddings_centered.npy", Xc)
    norms = np.linalg.norm(Xc, axis=1)
    print(f"wrote embeddings_centered.npy: {Xc.shape}, dtype {Xc.dtype}")
    print(f"row norms: min {norms.min():.6f}, max {norms.max():.6f}")


if __name__ == "__main__":
    main()
