# JiT reproduction — "Back to Basics: Let Denoising Generative Models Denoise"

A from-scratch, small-scale, **CPU-only** reproduction (full write-up: [REPORT.md](REPORT.md)) of

> Tianhong Li and Kaiming He. *Back to Basics: Let Denoising Generative Models Denoise.* CVPR 2026.
> [arXiv:2511.13720](https://arxiv.org/abs/2511.13720) · [official code](https://github.com/LTH14/JiT)

## The paper in one paragraph

Modern diffusion / flow models usually train the network to predict the **noise** (ε) or the
**velocity** (v = x − ε). The paper argues this is backwards: natural images lie on a
low-dimensional manifold, while noise is spread across every dimension. A network that predicts
the **clean image x** only has to output something on that manifold, so it stays easy even when
each input token is very high-dimensional. With x-prediction, a plain ViT on raw pixels with
huge 16×16 or 32×32 patches ("JiT", *Just image Transformers*) works well without a tokenizer,
VAE, or pretraining. With ε- or v-prediction, the same model fails catastrophically
(ImageNet-256 FID 8.6 vs. 372 / 97).

## What is reproduced here

| Paper experiment | Here | Status |
|---|---|---|
| Fig. 2 toy: 2-D data hidden in D-dim space (D = 2, 8, 16, 512), x / ε / v prediction | Same setup (5-layer 256-wide ReLU MLP, v-loss, random orthonormal projection), 2-D spiral data | ✅ done |
| Table 2: x / ε / v prediction at high patch-dim (ImageNet-256, p=16, 768-d) vs. low patch-dim (ImageNet-64, p=4, 48-d) | CIFAR-10 upsampled to 128 px with p=16 (768-d) vs. native 32 px with p=4 (48-d); both have 64 tokens | ✅ main effect reproduced, see [REPORT.md](REPORT.md) |
| JiT architecture | Reimplemented in `jit/model.py`: bottleneck patch embed, adaLN-Zero, SwiGLU, RMSNorm, qk-norm, 2-D RoPE, in-context class tokens | ✅ |
| Training / sampling | Logit-normal t (μ=−0.8, σ=0.8), v-loss with x-pred, clip 1−t at 0.05, AdamW(0.9, 0.95), EMA, label-drop 0.1, CFG, 50-step Heun | ✅ |

## Repository layout

```
jit/model.py      JiT transformer + toy MLP
jit/denoiser.py   x/ε/v prediction, x/ε/v loss, CFG, Heun/Euler ODE sampler
toy.py            Fig. 2 toy experiment
train_cifar.py    CIFAR-10 training (settings: high = 768-d patches, low = 48-d patches)
evaluate.py       sampling + FID (pytorch-fid Inception) vs CIFAR-10
summarize.py      builds results/summary.md
run_all.sh        runs everything
```

## Running it

```bash
pip install -r requirements.txt
python toy.py --steps 10000                                     # ~25 min on 4 CPU cores
python train_cifar.py --setting high --pred x --steps 4000      # ~50 min on 4 CPU cores
python evaluate.py --ckpt results/cifar/high_xpred_vloss/ckpt.pt --n 1000 --steps 25
python summarize.py
# or everything:  bash run_all.sh 4000 1000
```

### On a laptop / desktop without a GPU (e.g. 8 GB RAM, Windows)

Everything runs on CPU. Peak RAM is about 2 GB (CIFAR-10 is held in memory as float32, about 600 MB).
A lighter config that still shows the effect:

```powershell
python toy.py --steps 4000 --dims 2 16 512
python train_cifar.py --setting high --pred x   --steps 2000 --batch 32 --hidden 192 --depth 4
python train_cifar.py --setting high --pred eps --steps 2000 --batch 32 --hidden 192 --depth 4
python evaluate.py --ckpt results/cifar/high_xpred_vloss/ckpt.pt   --n 500 --steps 20
python evaluate.py --ckpt results/cifar/high_epspred_vloss/ckpt.pt --n 500 --steps 20
```

With a CUDA GPU, the scripts pick it up automatically (`--device cuda`).
