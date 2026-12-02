#!/usr/bin/env bash
# Full scaled-down reproduction. Defaults sized for a 4-core CPU (~6 h total).
# Usage: bash run_all.sh [STEPS] [N_FID]
set -e
STEPS=${1:-4000}
NFID=${2:-1000}
[ "${SKIP_TOY:-0}" = 1 ] || python toy.py --steps 10000 --out results/toy
for SETTING in high low; do
  for PRED in x eps v; do
    python train_cifar.py --setting $SETTING --pred $PRED --steps $STEPS --out results/cifar
    python evaluate.py --ckpt results/cifar/${SETTING}_${PRED}pred_vloss/ckpt.pt --n $NFID --steps 25 --cfg 2.0
  done
done
python summarize.py || true
