#!/usr/bin/env python3
"""Fit UMAP on the cached PCA-50 space with given n_neighbors.

Usage: umap_fit.py N_NEIGHBORS OUT.npy
"""
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    nn = int(sys.argv[1])
    out = Path(sys.argv[2])
    import umap

    x50 = np.load(DATA / "pca50.npy")
    reducer = umap.UMAP(n_neighbors=nn, min_dist=0.1, metric="euclidean",
                        random_state=42)
    xy = reducer.fit_transform(x50)
    np.save(out, xy)
    print(f"saved {out} shape={xy.shape}")


if __name__ == "__main__":
    main()
