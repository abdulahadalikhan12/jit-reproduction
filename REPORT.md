# Reproduction report: *Back to Basics: Let Denoising Generative Models Denoise* (JiT)

**Paper:** Tianhong Li, Kaiming He. CVPR 2026. [arXiv:2511.13720](https://arxiv.org/abs/2511.13720) · [official code](https://github.com/LTH14/JiT)
**This work:** a from-scratch PyTorch reimplementation, with the key experiments rerun at small scale on a **CPU only** (4 cores, no GPU). Total compute was about 6 hours.

---

## 1. Why this paper

* **Recent and high-impact.** It appeared at CVPR 2026, from Kaiming He's group (ResNet, MAE, Mask R-CNN). It questions a default that almost every modern diffusion model uses.
* **Active area.** Diffusion and flow-matching generative models are among the busiest topics in computer vision right now.
* **Reproducible on a consumer PC.** The core claim is a simple *ablation* (which quantity the network predicts), so it shows up even with small models and short training.

## 2. What the paper claims

A diffusion / flow model corrupts an image `x` with noise `ε`: `z_t = t·x + (1−t)·ε`. The network can be trained to output

* **ε** (the noise), the standard choice in DDPM and Stable Diffusion,
* **v = x − ε** (the "velocity"), the standard choice in flow matching (SD3, SiT), or
* **x** (the clean image).

The three are mathematically interchangeable (closed-form conversions, paper Table 1), so people usually treat the choice as a detail. The paper argues it is **not** a detail:

> **Manifold argument.** Natural images lie near a *low-dimensional manifold*, while ε and v are *full-dimensional* (they contain noise). When each token is high-dimensional (e.g. a 16×16×3 = 768-dim pixel patch) and the network is not much wider than that, predicting a full-dimensional target is very hard. Predicting `x` only requires outputting points on the manifold.

Consequences reported in the paper:

1. **Toy (Fig. 2):** 2-D data embedded in D dimensions. x-prediction works for every D; ε/v-prediction degrade at D=16 and **fail catastrophically at D=512**.
2. **ImageNet (Table 2):** with 768-d patches (256 px, p=16), x-pred reaches FID **8.6**, while v-pred gets **96.5** and ε-pred **372**. With small 48-d patches (64 px, p=4), all three are about equal (FID ≈ 3.5).
3. With x-prediction, a plain ViT on raw pixels with huge patches ("**JiT**") is a strong generator, with no VAE, no tokenizer, and no pre-training.

## 3. What was reimplemented

All code was written from the paper, with the official repository used only to confirm hyper-parameters.

| Component | File | Notes |
|---|---|---|
| JiT transformer | `jit/model.py` | Bottleneck (low-rank) linear patch embedding, adaLN-Zero blocks, SwiGLU MLP, RMSNorm, qk-norm, 2-D RoPE, in-context class tokens, fixed sin-cos position embedding |
| Denoiser | `jit/denoiser.py` | x / ε / v prediction × x / ε / v loss (all 9 cells of Table 2), denominators clipped at 0.05, logit-normal t ~ σ(N(−0.8, 0.8²)), label-drop 0.1 for CFG |
| Sampler | `jit/denoiser.py` | 50-step Heun ODE (Euler on the last step, as in the official code), classifier-free guidance on v |
| Toy experiment | `toy.py` | 5-layer, 256-wide ReLU MLP, random column-orthogonal projection P ∈ R^{D×2}, v-loss |
| CIFAR training / eval | `train_cifar.py`, `evaluate.py` | AdamW(0.9, 0.95), EMA, warm-up + constant LR, grad clip, FID via pytorch-fid Inception |

## 4. What was scaled down

| | Paper | This reproduction | Why |
|---|---|---|---|
| Dataset | ImageNet-1k (1.28 M images) | CIFAR-10 (50 k images) | Fits in RAM; downloads in minutes |
| High-dim setting | 256 px, p=16 → **768-d** tokens, 256 tokens | CIFAR upsampled to 128 px, p=16 → **768-d** tokens, 64 tokens | Same per-token dimension, which is the variable the paper's argument is about |
| Low-dim setting | 64 px, p=4 → **48-d** tokens | native 32 px, p=4 → **48-d** tokens, 64 tokens | Same per-token dimension; same token count as our high-dim setting, so compute is identical |
| Model | JiT-B: 12 layers, width 768, 131 M params | 6 layers, width 256, 4 heads, 8 in-context tokens, **7.4–7.7 M params** | CPU budget |
| Training | 200 epochs, batch 1024 (~250 k steps) | **4,000 steps, batch 64** (~5 epochs) | ≈45 min per run on 4 CPU cores |
| EMA | 0.9999 | 0.999 | Short training |
| FID | FID-50K vs ImageNet | **FID-1K** vs 10 k CIFAR-10 train images, 25 Heun steps, CFG 2.0 | Sampling cost; FID-1K is biased high, so compare numbers *within* this table only |
| Toy | (distribution not stated) | 2-D spiral, 10 k steps, batch 1024 | |

## 5. Results

### 5.1 Toy experiment: reproduced ✅

Sliced Wasserstein-1 distance between generated and true samples (lower is better), after projecting back to 2-D:

| prediction | D=2 | D=8 | D=16 | D=512 |
|---|---|---|---|---|
| **x** | **0.009** | **0.013** | **0.009** | **0.012** |
| ε | 0.016 | 0.027 | 0.048 | 3.925 (collapsed) |
| v | 0.009 | 0.017 | 0.027 | 0.377 (diffuse cloud) |

![toy](results/toy/toy_fig2.png)

This matches the paper's Fig. 2 qualitatively: x-prediction is unaffected by the ambient dimension D, ε and v get worse as D grows, and at D=512 ε-prediction fails completely.

### 5.2 CIFAR-10 prediction-target ablation (paper Table 2)

All runs use the v-loss, as in JiT.

| Patch dim | Prediction | **Ours** FID-1K (CFG 2.0) | Ours FID-1K (no CFG) | Paper FID-50K | Final v-loss (ours) |
|---|---|---|---|---|---|
| **768** | **x** | **121.2** | – | **8.62** | **0.044** |
| 768 | ε | 442.4 | – | 372.38 | ≈ 16–30 (never trains) |
| 768 | v | 346.5 | – | 96.53 | 0.87 (plateau) |
| 48 | **x** | **119.0** | 122.0 | 3.55 | 0.16 |
| 48 | ε | 208.0 | 213.2 | 3.63 | 0.16 |
| 48 | v | 215.0 | 220.6 | 3.46 | 0.16 |

![samples](results/figures/samples_grid.png)
![loss](results/figures/loss_curves.png)

**What reproduces**

1. **The headline result.** With 768-d patches, only x-prediction learns. ε-prediction produces pure static (FID 442, compared with the paper's 372). v-prediction produces recognisable but very noisy images (FID 347), so it ranks between the two, exactly the paper's ordering (x ≪ v < ε).
2. **The cause is the per-token dimension.** Changing *only* the patch dimension (same data, same model cost, same 64 tokens):
   * x-pred barely changes: **119 → 121**.
   * ε-pred: **208 → 442**.
   * v-pred: **215 → 347**.
3. **The training curves make it concrete.** At 48-d all three reach the *same* v-loss (0.16): the targets are interchangeable and the network learns them equally well. At 768-d, the ε-pred loss never decreases and the v-pred loss plateaus at 0.87, while x-pred drops to 0.044.

**What partially reproduces**

* In the low-dim (48-d) control, the paper finds the three targets equal (FID 3.46–3.63). We get *equal training losses*, but x-pred still has a better FID (119 vs. 208/215). This is **not** caused by guidance, because re-scoring without CFG gives the same gap (122 vs. 213/221). Our best explanation is the tiny training budget: at ~5 epochs, small per-step errors in ε/v are amplified by the `1/t` and `1/(1−t)` conversions during sampling, while x-pred outputs are already "image-like" and blurry, which FID rewards early on. With longer training we would expect the gap to close, as in the paper. We could not verify this within the CPU budget.

**What does not match (expected)**

* **Absolute FIDs** (119 vs. 3.5–8.6) are far from the paper's. The model is 17× smaller, it trains for ~2% of the paper's steps on a 25× smaller dataset, and FID-1K is biased upward compared with FID-50K. None of the paper's conclusions depend on absolute FID.

## 6. Conclusion

At well under 1/10,000th of the paper's compute, we reproduce its central claim. **When patches are high-dimensional, predicting the clean image works and predicting noise or velocity breaks down**, and the breakdown is caused by the per-token dimensionality, not by the data or the model size. The toy experiment matches the paper. The CIFAR-10 ablation reproduces the ordering and the "collapse" phenomenon. The low-dim control reproduces equal training losses but not equal FIDs, which we attribute to the very short training.

## 7. How to rerun

See `README.md`. In short:

```bash
pip install -r requirements.txt
bash run_all.sh 4000 1000      # ~6 h on 4 CPU cores; resumable
python make_figures.py
```

For an 8 GB-RAM laptop with no GPU, use the lighter config in the README (smaller model, 2,000 steps, high-dim x vs. ε only), which shows the main effect in about 1–2 hours.
