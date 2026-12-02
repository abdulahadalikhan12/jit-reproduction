"""Figures for the report: v-loss training curves and a sample-grid comparison."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

RUNS = [(s, p) for s in ["high", "low"] for p in ["x", "eps", "v"]]
COL = {"x": "#1f77b4", "eps": "#d62728", "v": "#ff7f0e"}
LABEL = {"high": "768-d patches (128px, p=16)", "low": "48-d patches (32px, p=4)"}


def main(root="results/cifar", out="results/figures"):
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, s in zip(axes, ["high", "low"]):
        for p in ["x", "eps", "v"]:
            f = f"{root}/{s}_{p}pred_vloss/train_log.json"
            if not os.path.exists(f):
                continue
            log = json.load(open(f))
            ax.plot([r["step"] for r in log], [r["loss"] for r in log], label=f"{p}-pred", color=COL[p])
        ax.set_yscale("log"); ax.set_title(LABEL[s]); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("v-loss (log)"); axes[0].legend()
    plt.tight_layout(); plt.savefig(f"{out}/loss_curves.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for ax, (s, p) in zip(axes.flat, RUNS):
        d = f"{root}/{s}_{p}pred_vloss"
        ax.axis("off")
        if os.path.exists(f"{d}/samples_cfg2.0.png"):
            ax.imshow(mpimg.imread(f"{d}/samples_cfg2.0.png"))
        fid = json.load(open(f"{d}/fid.json")) if os.path.exists(f"{d}/fid.json") else {}
        fid = f"{fid['cfg2.0_n1000_steps25']:.1f}" if "cfg2.0_n1000_steps25" in fid else "-"
        ax.set_title(f"{p}-pred, {LABEL[s]}\nFID-1K = {fid}", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{out}/samples_grid.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
