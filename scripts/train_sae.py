"""Train a TopK sparse autoencoder on the document embeddings.

h = TopK(W_enc x + b_enc, k);  x_hat = h @ W_dec.T + b_dec
W_dec columns (feature directions) are re-normalized to unit length after
each optimizer step. Loss is plain MSE.

Outputs under data/sae/:
  decoder.npy          (D, 768) unit-norm feature directions
  cluster_profiles.npy (n_clusters, D) mean activation per cluster
  feature_topdocs.npy  (D, 20) doc indices with the highest activation
  train_log.json       per-epoch MSE / dead-feature fraction
  config.json          hyperparameters

Usage: python train_sae.py [--dict 8192] [--k 32] [--epochs 30]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_dict: int, k: int):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d_in, d_dict)
        self.dec_bias = nn.Parameter(torch.zeros(d_in))
        w = torch.randn(d_in, d_dict) / np.sqrt(d_in)
        self.w_dec = nn.Parameter(w)  # (d_in, D); column j = feature j direction

    def forward(self, x):
        pre = self.enc(x)
        topv, idx = torch.topk(pre, self.k, dim=-1)
        h = torch.zeros_like(pre).scatter(-1, idx, torch.relu(topv))
        x_hat = h @ self.w_dec.T + self.dec_bias
        return x_hat, h

    @torch.no_grad()
    def normalize_decoder(self):
        norms = self.w_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.w_dec.div_(norms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", type=int, default=8192)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    X = np.load(DATA / "embeddings_full.npy").astype(np.float32)
    labels = np.load(DATA / "leiden_labels.npy")
    clusters = sorted(set(labels.tolist()))
    Xt = torch.from_numpy(X).to(device)
    n, d_in = Xt.shape

    torch.manual_seed(42)
    model = TopKSAE(d_in, args.dict, args.k).to(device)
    # Initialize decoder columns from random documents (unit vectors).
    with torch.no_grad():
        init_idx = torch.randperm(n)[: args.dict]
        model.w_dec.copy_(Xt[init_idx].T)
        model.normalize_decoder()
        model.enc.weight.copy_(model.w_dec.T * 0.1)
        model.enc.bias.zero_()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log = []
    for epoch in range(args.epochs):
        t0 = time.time()
        perm = torch.randperm(n, device=device)
        total, seen = 0.0, 0
        fired = torch.zeros(args.dict, device=device)
        for i in range(0, n, args.bs):
            xb = Xt[perm[i : i + args.bs]]
            x_hat, h = model(xb)
            loss = ((x_hat - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            model.normalize_decoder()
            total += loss.item() * len(xb)
            seen += len(xb)
            fired += (h > 0).sum(dim=0)
        sched.step()
        dead = float((fired == 0).float().mean())
        # Resample dead features onto high-error documents (dead-feature
        # revival; without this a plain TopK SAE loses most of its
        # dictionary in the first epochs).
        n_dead = int((fired == 0).sum())
        if n_dead and epoch < args.epochs - 1:
            with torch.no_grad():
                s_idx = torch.randperm(n, device=device)[:8192]
                xs = Xt[s_idx]
                xh, _ = model(xs)
                err = ((xh - xs) ** 2).sum(dim=1)
                order = torch.argsort(err, descending=True)
                pick = order[torch.arange(n_dead, device=device) % len(order)]
                src = xs[pick]
                dead_mask = fired == 0
                model.w_dec[:, dead_mask] = src.T
                model.normalize_decoder()
                model.enc.weight[dead_mask] = src * 0.1
                model.enc.bias[dead_mask] = 0.0
            print(f"  resampled {n_dead} dead features", flush=True)
        mse = total / seen
        log.append({"epoch": epoch + 1, "mse": mse, "dead_frac": dead})
        print(f"epoch {epoch + 1}: mse {mse:.5f} dead {dead:.3f} ({time.time() - t0:.0f}s)", flush=True)

    out = DATA / "sae"
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        dec = model.w_dec.detach().cpu().numpy().T  # (D, d_in)
        dec = dec / np.linalg.norm(dec, axis=1, keepdims=True)
        np.save(out / "decoder.npy", dec.astype(np.float32))

        profiles = np.zeros((len(clusters), args.dict), dtype=np.float32)
        topdocs = np.zeros((args.dict, 20), dtype=np.int64)
        topvals = np.full((args.dict, 20), -np.inf, dtype=np.float32)
        counts = np.zeros(len(clusters))
        for i in range(0, n, 4096):
            xb = Xt[i : i + 4096]
            _, h = model(xb)
            hn = h.cpu().numpy()
            for ci, c in enumerate(clusters):
                mask = labels[i : i + len(xb)] == c
                if mask.any():
                    profiles[ci] += hn[mask].sum(axis=0)
                    counts[ci] += mask.sum()
            # running top-20 per feature
            cand_idx = np.argsort(-hn, axis=0)[:20]
            for j in range(args.dict):
                vals = hn[cand_idx[:, j], j]
                docs = cand_idx[:, j] + i
                merged_v = np.concatenate([topvals[j], vals])
                merged_d = np.concatenate([topdocs[j], docs])
                keep = np.argsort(-merged_v)[:20]
                topvals[j], topdocs[j] = merged_v[keep], merged_d[keep]
        profiles = profiles / counts[:, None]
        np.save(out / "cluster_profiles.npy", profiles)
        np.save(out / "feature_topdocs.npy", topdocs)
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    print("wrote data/sae/{decoder,cluster_profiles,feature_topdocs}.npy")


if __name__ == "__main__":
    main()
