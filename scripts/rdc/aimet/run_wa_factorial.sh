#!/usr/bin/env bash
# Full factorial of the decoder blocks: g_s, hyper and context each take fp32 or one of the nine
# pairs of the one-block grid (W 10/8/6 x A 12/10/8); g_a stays fp32. 1000 configurations per
# rate point, measured in a fixed random order so that an interrupted run is a uniform sample.
# Written apart from cells_wa, so the maps built from that directory do not change.
# One process per rate point in parallel; resumable. Run it detached, since it takes hours:
#
#   setsid nohup bash scripts/rdc/aimet/run_wa_factorial.sh > logs/rdc_wa_factorial.log 2>&1 < /dev/null &
set -u
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RATES=${RATES:-"D01-A040 D03-A040 D10-A040 D11-A040 D13-A040"}
GRID=FP32,W10A12,W10A10,W10A8,W8A12,W8A10,W8A8,W6A12,W6A10,W6A8
OUT=results/rdc/cells_wa_factorial
mkdir -p logs "$OUT"
for r in $RATES; do
  python -u scripts/rdc/aimet/sweep_wa.py --rates "$r" --families mixed \
    --menu_g_s "$GRID" --menu_hyper "$GRID" --menu_context "$GRID" --menu_g_a FP32 \
    --mixed_scheme tf_enhanced --shuffle_seed 1130 --out_dir "$OUT" \
    >> "logs/rdc_factorial_kodak__${r}.log" 2>&1 &
done
wait
echo "factorial finished ($(date +%H:%M))"
