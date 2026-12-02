"""Scaled-down version of the paper's Table 2: x- vs eps- vs v-prediction (all with v-loss).

Paper setting (ImageNet):            ours (CIFAR-10, class-conditional):
  (a) 256px, patch 16 -> 768-d tokens  "high":  CIFAR upsampled to 128px, patch 16 -> 768-d tokens
  (b) 64px,  patch 4  -> 48-d tokens   "low":   CIFAR native 32px,        patch 4  -> 48-d tokens
Both of our settings have 8x8 = 64 tokens, so the transformer does the same
amount of work; only the per-token (patch) dimensionality changes, which is
the variable the paper's argument is about.

Usage:
  python train_cifar.py --setting high --pred x --steps 6000 --out results/cifar
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from jit import Denoiser, JiT

SETTINGS = {"low": dict(img_size=32, patch=4), "high": dict(img_size=128, patch=16)}


def load_cifar(root):
    ds = torchvision.datasets.CIFAR10(root, train=True, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 127.5 - 1  # [-1, 1]
    return x, torch.tensor(ds.targets)


def prep(x, img_size):
    if torch.rand(()) < 0.5:
        x = x.flip(3)  # random horizontal flip (batch-level is enough here)
    if img_size != x.shape[-1]:
        x = F.interpolate(x, size=img_size, mode="bicubic", align_corners=False).clamp(-1, 1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=SETTINGS, default="high")
    ap.add_argument("--pred", choices=["x", "eps", "v"], default="x")
    ap.add_argument("--loss", choices=["x", "eps", "v"], default="v")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--bottleneck", type=int, default=128)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--P_mean", type=float, default=-0.8)
    ap.add_argument("--P_std", type=float, default=0.8)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/cifar")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=250, help="checkpoint interval for resuming")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    name = f"{args.setting}_{args.pred}pred_{args.loss}loss"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    dev = args.device

    X, Y = load_cifar(args.data)
    cfg = SETTINGS[args.setting]
    net = JiT(img_size=cfg["img_size"], patch=cfg["patch"], hidden=args.hidden, depth=args.depth,
              heads=args.heads, bottleneck=args.bottleneck, num_classes=10).to(dev)
    den = Denoiser(net, pred=args.pred, loss=args.loss, P_mean=args.P_mean, P_std=args.P_std,
                   num_classes=10)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))  # warmup then constant
    print(f"{name}: {sum(p.numel() for p in net.parameters())/1e6:.2f}M params, device={dev}", flush=True)

    log, t0, start = [], time.time(), 1
    state_path = os.path.join(out, "state.pt")
    if os.path.exists(state_path):  # resume an interrupted run
        st = torch.load(state_path, map_location="cpu")
        net.load_state_dict(st["model"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"]); log = st["log"]; start = st["step"] + 1
        print(f"resumed from step {st['step']}", flush=True)
    for step in range(start, args.steps + 1):
        idx = torch.randint(0, X.shape[0], (args.batch,))
        x, y = prep(X[idx], cfg["img_size"]).to(dev), Y[idx].to(dev)
        loss = den(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - args.ema)
        if step % 100 == 0 or step == 1:
            log.append({"step": step, "loss": loss.item(), "sec": time.time() - t0})
            print(f"step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
        if step % args.save_every == 0:
            torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": torch.get_rng_state(), "log": log, "step": step},
                       state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)

    torch.save({"args": vars(args), "model": net.state_dict(), "ema": ema.state_dict()}, os.path.join(out, "ckpt.pt"))
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
