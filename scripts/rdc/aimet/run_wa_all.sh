#!/usr/bin/env bash
# The whole weight + activation sweep, in the order it was run. Every step is resumable
# (configurations already in a cell are skipped), so this can be re-run after an
# interruption. Run it detached, since it takes hours:
#
#   setsid nohup bash scripts/rdc/aimet/run_wa_all.sh > logs/rdc_wa_all.log 2>&1 < /dev/null &
set -u
RUN=scripts/rdc/aimet/run_wa_sweep.sh

# 1. the whole codec at one (W, A) pair
bash $RUN --families uniform --schemes tf_enhanced

# 2. one block at a time: what each pair costs each block on its own
bash $RUN --families one-block --block_w 10,8,6 --block_a 12,10,8

# 3. per-block menus from step 2, then their full factorial
python scripts/rdc/aimet/block_menus.py
MENUS=$(python -c "
import json
b = json.load(open('results/rdc/aimet/wa_block_menus.json'))['blocks']
print(' '.join(f'--menu_{k} ' + ','.join(b[k]['menu']) for k in ('g_s', 'hyper', 'context')))")
bash $RUN --families mixed $MENUS

# 4. the decoder at one near-lossless pair, encoder in fp32
for pair in W12A16 W16A16 W12A12; do
  bash $RUN --families mixed --menu $pair
done
echo "=== mixed families done ($(date +%H:%M)) ==="

# 5. the uniform grid under the other two calibration schemes
bash $RUN --families uniform --schemes minmax,percentile
echo "=== pipeline done ($(date +%H:%M)) ==="
