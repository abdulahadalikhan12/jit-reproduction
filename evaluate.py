"""Sample from a trained checkpoint and compute FID against CIFAR-10.

All samples are resized to 32x32 before FID so both settings are scored against
the same reference (CIFAR-10 training images). Note: FID on a few thousand samples
is biased upward vs. the paper's FID-50K; compare numbers *within* this repo.

Usage:
  python evaluate.py --ckpt results/cifar/high_xpred_vloss/ckpt.pt --n 2000 --cfg 2.0
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from scipy import linalg
from pytorch_fid.inception import InceptionV3

from jit import Denoiser, JiT
from train_cifar import SETTINGS


@torch.no_grad()
def inception_feats(imgs, model, bs=200, dev="cpu"):
    """imgs in [-1,1], (N,3,H,W). Returns (N,2048) pool3 features."""
    feats = []
    for i in range(0, len(imgs), bs):
        b = ((imgs[i:i + bs] + 1) / 2).clamp(0, 1).to(dev)  # pytorch-fid expects [0,1]
        feats.append(model(b)[0].squeeze(-1).squeeze(-1).cpu())
    return torch.cat(feats).double().numpy()


def fid_from_feats(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def reference_feats(data, n, model, dev, cache):
    if os.path.exists(cache):
        return np.load(cache)
    ds = torchvision.datasets.CIFAR10(data, train=True, download=True)
    g = np.random.default_rng(0)
    idx = g.choice(len(ds.data), n, replace=False)
    x = torch.from_numpy(ds.data[idx]).permute(0, 3, 1, 2).float() / 127.5 - 1
    f = inception_feats(x, model, dev=dev)
    np.save(cache, f)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n_ref", type=int, default=10000)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    s = SETTINGS[a["setting"]]
    net = JiT(img_size=s["img_size"], patch=s["patch"], hidden=a["hidden"], depth=a["depth"],
              heads=a["heads"], bottleneck=a["bottleneck"], num_classes=10)
    net.load_state_dict(ck["ema"])
    net.to(dev).eval()
    den = Denoiser(net, pred=a["pred"], loss=a["loss"], num_classes=10)

    torch.manual_seed(0)
    samples = []
    for i in range(0, args.n, args.bs):
        b = min(args.bs, args.n - i)
        y = torch.arange(i, i + b, device=dev) % 10  # balanced classes
        z = den.sample((b, 3, s["img_size"], s["img_size"]), y, steps=args.steps, cfg=args.cfg, device=dev)
        samples.append(z.clamp(-1, 1).cpu())
        print(f"sampled {i + b}/{args.n}", flush=True)
    imgs = torch.cat(samples)
    out_dir = os.path.dirname(args.ckpt)
    torchvision.utils.save_image((imgs[:100] + 1) / 2, os.path.join(out_dir, f"samples_cfg{args.cfg}.png"), nrow=10)
    imgs32 = F.interpolate(imgs, size=32, mode="bicubic", align_corners=False).clamp(-1, 1) if imgs.shape[-1] != 32 else imgs

    inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    ref = reference_feats(args.data, args.n_ref, inc, dev, os.path.join(args.data, f"cifar_ref_feats_{args.n_ref}.npy"))
    fid = fid_from_feats(inception_feats(imgs32, inc, dev=dev), ref)
    print(f"FID-{args.n} (cfg={args.cfg}) = {fid:.2f}")
    res_path = os.path.join(out_dir, "fid.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res[f"cfg{args.cfg}_n{args.n}_steps{args.steps}"] = fid
    json.dump(res, open(res_path, "w"), indent=2)


if __name__ == "__main__":
    main()
