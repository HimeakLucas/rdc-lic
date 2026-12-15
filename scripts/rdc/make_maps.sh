#!/usr/bin/env bash
# Every map variant of the weight + activation study, from the cells on disk.
set -eu
MAP="python scripts/rdc/application_map.py"
$MAP --cost curve --tag curva
$MAP --cost point --tag ponto
$MAP --cost curve --families uniform --tag curva_uniforme
$MAP --cost curve --max_mse_ratio 0 --tag curva_semfiltro
$MAP --cost curve --labels "FP32;W16A16;W8A8;s8/10 h8/10 c8/10" --tag curva_4candidatas
