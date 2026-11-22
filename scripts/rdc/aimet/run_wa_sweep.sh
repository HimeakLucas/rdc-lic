#!/usr/bin/env bash
# Weight + activation sweep, one process per rate point in parallel.
# Arguments are passed through to sweep_wa.py. Cells are resumable and keyed by
# configuration name, so families can be added by calling this again - but never run
# two copies at once: they would rewrite the same cell files.
#
#   bash scripts/rdc/aimet/run_wa_sweep.sh --families uniform --schemes tf_enhanced
set -u
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RATES=${RATES:-"D01-A040 D03-A040 D10-A040 D11-A040 D13-A040"}
mkdir -p logs
for r in $RATES; do
  python -u scripts/rdc/aimet/sweep_wa.py --rates "$r" "$@" >> "logs/rdc_cells_wa_kodak__${r}.log" 2>&1 &
done
wait
echo "sweep finished: $*  ($(date +%H:%M))"
