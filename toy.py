"""Toy experiment (paper Sec. 3.3 / Fig. 2): low-dim data buried in a high-dim space.

2-D data x_hat is mapped into R^D by a fixed random column-orthogonal matrix P
(P^T P = I), x = P x_hat. A 5-layer ReLU MLP (256 hidden) is trained with the
v-loss, its output interpreted as x, eps or v. Samples are projected back with
P^T and plotted. Paper finding: only x-prediction survives as D grows; eps/v
struggle at D=16 and fail at D=512.

The paper does not specify the 2-D distribution; we use a 2-D spiral.

Usage:  python toy.py --steps 20000 --out results/toy
"""
import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jit import Denoiser, ToyMLP


def spiral(n, g):
    th = torch.sqrt(torch.rand(n, generator=g)) * 3 * math.pi
    r = th / (3 * math.pi)
    pts = torch.stack([r * torch.cos(th), r * torch.sin(th)], 1)
    return pts + 0.02 * torch.randn(n, 2, generator=g)


def sliced_w1(a, b, n_proj=128, seed=0):
    """Sliced Wasserstein-1 distance between two 2-D point clouds (quantitative score)."""
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(n_proj, generator=g) * math.pi
    dirs = torch.stack([ang.cos(), ang.sin()], 1)
    pa, pb = (a @ dirs.T).sort(0)[0], (b @ dirs.T).sort(0)[0]
    return (pa - pb).abs().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 8, 16, 512])
    ap.add_argument("--preds", nargs="+", default=["x", "eps", "v"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_samples", type=int, default=4000)
    ap.add_argument("--out", default="results/toy")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    ref = spiral(args.n_samples, g)

    results, samples = {}, {}
    for D in args.dims:
        P = torch.linalg.qr(torch.randn(D, 2, generator=g))[0]  # fixed column-orthogonal projection
        for pred in args.preds:
            torch.manual_seed(0)
            net = ToyMLP(D)
            # Toy runs: uniform-ish time sampling (P_mean=0, P_std=1) since the paper's logit-normal
            # shift was tuned for images; label dropout off (unconditional).
            den = Denoiser(net, pred=pred, loss="v", P_mean=0.0, P_std=1.0, label_drop=0.0)
            opt = torch.optim.Adam(net.parameters(), lr=args.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
            t0 = time.time()
            for step in range(args.steps):
                x = spiral(args.batch, g) @ P.T
                loss = den(x)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            net.eval()
            gen = den.sample((args.n_samples, D), steps=50, method="heun") @ P
            gen = torch.nan_to_num(gen, nan=1e3).clamp(-5, 5)
            sw = sliced_w1(gen, ref)
            results[f"D={D},{pred}"] = {"sliced_W1": sw, "final_loss": loss.item(), "sec": time.time() - t0}
            samples[(D, pred)] = gen.numpy()
            print(f"D={D:4d} pred={pred:3s} loss={loss.item():.4f} SW1={sw:.4f} ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(args.out, "toy_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(len(args.preds), len(args.dims), figsize=(3 * len(args.dims), 3 * len(args.preds)))
    axes = np.atleast_2d(axes)
    for i, pred in enumerate(args.preds):
        for j, D in enumerate(args.dims):
            ax = axes[i, j]
            ax.scatter(ref[:, 0], ref[:, 1], s=1, c="lightgray")
            s = samples[(D, pred)]
            ax.scatter(s[:, 0], s[:, 1], s=1, c="tab:blue")
            ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{pred}-pred, D={D}\nSW1={results[f'D={D},{pred}']['sliced_W1']:.3f}", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "toy_fig2.png"), dpi=150)


if __name__ == "__main__":
    main()
