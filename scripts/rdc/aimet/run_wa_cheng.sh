#!/usr/bin/env bash
# Cheng2020-attn sweep: one process per quality level, in parallel. First the uniform and one-block
# families, then the decoder factorial in a seeded random order. Resumable. Run it detached:
#
#   setsid nohup bash scripts/rdc/aimet/run_wa_cheng.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GRID=FP32,W10A12,W10A10,W10A8,W8A12,W8A10,W8A8,W6A12,W6A10,W6A8
OUT=results/rdc/cells_wa_cheng2020
mkdir -p logs "$OUT"
for r in q1 q2 q3 q4 q5 q6; do
  (
    python scripts/rdc/aimet/sweep_wa_cheng.py --rates "$r" --families uniform,one-block --out_dir "$OUT" &&
    python scripts/rdc/aimet/sweep_wa_cheng.py --rates "$r" --families mixed --menu "$GRID" --menu_g_a FP32 \
      --shuffle_seed 1130 --out_dir "$OUT"
  ) > "logs/rdc_cheng_kodak__${r}.log" 2>&1 &
done
wait
