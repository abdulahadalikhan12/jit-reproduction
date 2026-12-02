#!/usr/bin/env bash
# Full scaled-down reproduction. Defaults sized for a 4-core CPU (~6 h total).
# Re-running is safe: finished runs are skipped and interrupted runs resume from their last checkpoint.
# Usage: bash run_all.sh [STEPS] [N_FID]
set -e
STEPS=${1:-4000}
NFID=${2:-1000}
[ "${SKIP_TOY:-0}" = 1 ] || [ -f results/toy/toy_results.json ] || python toy.py --steps 10000 --out results/toy
for SETTING in high low; do
  for PRED in x eps v; do
    RUN=results/cifar/${SETTING}_${PRED}pred_vloss
    [ -f $RUN/fid.json ] && continue
    [ -f $RUN/ckpt.pt ] || python train_cifar.py --setting $SETTING --pred $PRED --steps $STEPS --out results/cifar
    python evaluate.py --ckpt $RUN/ckpt.pt --n $NFID --steps 25 --cfg 2.0
  done
done
python summarize.py || true
