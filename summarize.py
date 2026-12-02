"""Collect results into results/summary.md (toy SW1 table + CIFAR FID table vs. the paper)."""
import glob
import json
import os

PAPER = {  # Table 2, FID-50K, v-loss row, 200 epochs w/ CFG
    "high": {"x": 8.62, "eps": 372.38, "v": 96.53},  # ImageNet 256, JiT-B/16 (768-d patches)
    "low": {"x": 3.55, "eps": 3.63, "v": 3.46},      # ImageNet 64, JiT-B/4 (48-d patches)
}


def main():
    lines = ["# Results summary", ""]
    toy = "results/toy/toy_results.json"
    if os.path.exists(toy):
        r = json.load(open(toy))
        dims = sorted({int(k.split(",")[0][2:]) for k in r})
        lines += ["## Toy experiment (sliced Wasserstein-1 to the true spiral; lower is better)", "",
                  "| prediction | " + " | ".join(f"D={d}" for d in dims) + " |",
                  "|---|" + "---|" * len(dims)]
        for p in ["x", "eps", "v"]:
            lines.append(f"| {p} | " + " | ".join(f"{r[f'D={d},{p}']['sliced_W1']:.3f}" for d in dims) + " |")
        lines.append("")

    lines += ["## CIFAR-10 ablation (v-loss; FID-1K vs CIFAR-10 train, ours) vs paper (FID-50K, ImageNet)", "",
              "| setting | patch dim | prediction | ours FID (CFG 2.0) | ours FID (no CFG) | paper FID |",
              "|---|---|---|---|---|---|"]
    for setting, pdim in [("high", 768), ("low", 48)]:
        for p in ["x", "eps", "v"]:
            f = f"results/cifar/{setting}_{p}pred_vloss/fid.json"
            d = json.load(open(f)) if os.path.exists(f) else {}
            g = lambda k: f"{d[k]:.1f}" if k in d else "-"
            lines.append(f"| {setting} | {pdim} | {p} | {g('cfg2.0_n1000_steps25')} | {g('cfg1.0_n1000_steps25')} | {PAPER[setting][p]} |")
    out = "\n".join(lines) + "\n"
    open("results/summary.md", "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
