# Results summary

## Toy experiment (sliced Wasserstein-1 to the true spiral; lower is better)

| prediction | D=2 | D=8 | D=16 | D=512 |
|---|---|---|---|---|
| x | 0.009 | 0.013 | 0.009 | 0.012 |
| eps | 0.016 | 0.027 | 0.048 | 3.925 |
| v | 0.009 | 0.017 | 0.027 | 0.377 |

## CIFAR-10 ablation (v-loss; FID-1K vs CIFAR-10 train, ours) vs paper (FID-50K, ImageNet)

| setting | patch dim | prediction | ours FID (CFG 2.0) | ours FID (no CFG) | paper FID |
|---|---|---|---|---|---|
| high | 768 | x | 121.2 | - | 8.62 |
| high | 768 | eps | 442.4 | - | 372.38 |
| high | 768 | v | 346.5 | - | 96.53 |
| low | 48 | x | 119.0 | 122.0 | 3.55 |
| low | 48 | eps | 208.0 | 213.2 | 3.63 |
| low | 48 | v | 215.0 | 220.6 | 3.46 |
