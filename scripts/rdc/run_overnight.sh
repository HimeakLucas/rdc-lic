#!/usr/bin/env bash
# Rate-outer sweep: every corpus at one rate point before moving to the next.
# The cross-domain question needs breadth across corpora, not depth across rate
# points, so the mid rate completes for all seven corpora first. Cells already on
# disk are skipped, so this is safe to re-run after an interruption.
set -u
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CORPORA=${CORPORA:-kodak,oct,xray,dior,documents,retina,rico}
LIMIT=${LIMIT:-150}
for rate in D10-A040 D01-A040 D13-A040; do
  echo "=============== rate point $rate  ($(date +%H:%M)) ==============="
  python -u scripts/rdc/sweep_all_corpora.py \
      --limit "$LIMIT" --corpora "$CORPORA" --rates "$rate" \
      --out_dir results/rdc/cells
done
echo "=============== all rate points done ($(date +%H:%M)) ==============="
