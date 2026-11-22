# AIMET environment

AIMET (`aimet-torch` 2.42.0) needs Python >= 3.10, so it lives in its own conda env,
`aimet`, next to the `stanh` env (py3.8, torch 2.4.1+cu121). The `stanh` env produced
every existing result and is left untouched.

## Install

```bash
~/miniconda3/bin/conda create -y -n aimet python=3.10
P=~/miniconda3/envs/aimet/bin/python

# 1. AIMET, letting pip pick torch. It picks torch 2.14.1+cu130.
$P -m pip install aimet-torch

# 2. cu130 needs driver >= 580; this host has 570 (CUDA 12.8), so
#    torch.cuda.is_available() is False. Swap in the SAME torch version, cu126 build.
#    Remove the CUDA-13 runtime wheels first so they cannot shadow the 12.x libraries.
$P -m pip uninstall -y torch torchvision triton cuda-toolkit cuda-bindings cuda-pathfinder \
    nvidia-cusparselt-cu13 nvidia-nvtx nvidia-nvshmem-cu13 nvidia-nvjitlink nvidia-nccl-cu13 \
    nvidia-curand nvidia-cufile nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cuda-cupti \
    nvidia-cusparse nvidia-cufft nvidia-cublas nvidia-cusolver nvidia-cudnn-cu13
$P -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

# 3. What src/ imports on the evaluation path (no wandb).
$P -m pip install compressai==1.2.8 torchac range_coder pytorch-msssim timm torchvision \
    scipy pandas seaborn matplotlib pillow
# torchac JIT-compiles a C++ extension on first import and needs ninja.
$P -m pip install ninja
```

Or, to reproduce the exact set: `pip install -r scripts/rdc/aimet/requirements-aimet.txt`
(note the two `+cu126` pins need `--extra-index-url https://download.pytorch.org/whl/cu126`).

Known pip warning, left as is: `compressai==1.2.8` pins `numpy<2` (1.26.4 installed),
while `ml-dtypes 0.6.0` (pulled by AIMET's onnx stack) declares `numpy>=2`. Every import
below succeeds; AIMET's ONNX export path has not been exercised.

AIMET 2.42.0 ships no native `.so` (pure Python), so there is no ABI coupling to torch.

## Run

```bash
export PYTHONPATH=src
export PATH="$HOME/miniconda3/envs/aimet/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "from aimet_torch import QuantizationSimModel; \
import compressai, torchac, range_coder, pytorch_msssim, timm, torch; \
print(torch.__version__, torch.cuda.is_available())"
python scripts/rdc/aimet/env_gates.py      # -> results/rdc/aimet/env_gates.json
```

Import check: passes. `aimet_torch 2.42.0 | torch 2.14.1+cu126 | CUDA True (RTX 4090) |
cuDNN 9.10.2 | numpy 1.26.4 | compressai 1.2.8`.

## Gate 0 — numerical parity with the `stanh` env: FAIL (environment change)

Kodak (24 images), rate point D10-A040, likelihood rate, padding to a multiple of 64,
model built by `codec_cost.build_anchor_model`. Reference: the `fp32` point of
`results/rdc/cells/kodak__D10-A040.json`. Criterion: dbpp = 0 exactly, |dPSNR| <= 1e-4 dB.

| | reference (`stanh`) | `aimet` env | delta |
|---|---|---|---|
| bpp  | 0.4009945585081975 | 0.40097429354985553 | **-2.026e-05** |
| psnr | 33.54283168183918  | 33.54203157612846   | **-8.001e-04 dB** |
| mse  | 31.409386436144512 | 31.414650917053222  | +5.264e-03 |

Per image: 0/24 bpp bit-identical, max |dbpp| 5.15e-04 (0.14 % relative, mixed sign:
8 up, 16 down), max |dPSNR| 1.31e-02 dB.

Control: the same script run in the `stanh` env reproduces the reference with dbpp = 0
on 24/24 images and dPSNR = -1.5e-07 dB, so the gap comes from the environment
(torch 2.4.1 / cuDNN 9.1.0 -> torch 2.14.1 / cuDNN 9.10.2), not from the script. TF32
flags are identical in both envs (cuDNN TF32 on, matmul TF32 off). Within the `aimet`
env the bpp is bit-identical across runs.

**Decision:** the `aimet` env is the measuring stick from here on. Results from the two
envs are not mixed.

## Re-measured cells (new measuring stick)

```bash
python scripts/rdc/sweep_all_corpora.py --corpora kodak --limit 24 \
    --out_dir results/rdc/cells_env_aimet
python scripts/rdc/aimet/env_effect.py   # -> results/rdc/aimet/env_effect_kodak.json
```

`results/rdc/cells/` (the `stanh` env) is kept untouched as the record of the old stick.
Every new cell carries a `provenance` field (python, torch, CUDA, cuDNN, GPU).
The D10 fp32 point of the new cells is bit-identical in bpp to Gate 0 above.

Effect of the change on Kodak (341 configurations x 3 rate points):

- winner map: 31 winners in both; **2 of 341** configurations change status
  (lost `all/w2/pt/percentile`, gained `mix/g_a32-g_s4-hyper6-context8/pc/minmax`); the
  winner changes on 1.35 % of the (lambda, gamma) plane, the same on each stick's own
  grid and on a shared grid.
- g_s-only configurations keep dbpp = 0 per image: 60/60 measurements in both sticks.
- fp32 never wins, in both sticks.
- free complexity at 1 %: -42.8 % BOPs via `mix/g_a32-g_s32-hyper6-context8/pc/minmax`
  in both (drate +0.63 % -> +0.64 %, dMSE +0.27 % -> +0.26 %).
- cloud shift: median relative dbpp 7.4e-05, p99 6.0e-02, max 0.21. The large shifts are
  all `percentile` configurations at 2-3 bits (MSE in the thousands). Cause, checked on
  the quantized weights themselves: `minmax` grids are bit-identical across envs,
  `percentile` grids are not (`torch.quantile` on GPU changed between torch versions).
  Restricted to configurations within 2x the fp32 MSE: max relative dbpp 1.2 %, dMSE 4.2 %.

## Gate 1 — QuantSim on `g_s`, W8A8: PASS

```bash
python scripts/rdc/aimet/env_gates.py    # -> results/rdc/aimet/env_gates.json
```

`g_s` contains GDN, whose reparametrization uses `LowerBound`; AIMET refuses unknown leaf
modules. `quant_defs.py` excludes `LowerBound` and registers GDN as a leaf with a quantized
output. Keeping GDN beta/gamma in fp32 is a methodological choice, not a workaround: it is
the convention of the in-house sweep, which also keeps biases, the STanH parameters and the
entropy bottleneck's density matrices in fp32. Only conv / deconv / linear weights are
quantized, in both quantizers.

`min_max` scheme (`post_training_tf` no longer exists in 2.42), per-channel symmetric
8-bit weights (AIMET default), per-tensor asymmetric 8-bit activations, encodings from
the first 16 Kodak images. 46 weights quantized (every conv/deconv/linear of `g_s`),
87 activation quantizers.

| | fp32 (`aimet` env) | g_s W8A8 | delta |
|---|---|---|---|
| bpp  | 0.40097429354985553 | 0.40097429354985553 | 0 (24/24 per image) |
| psnr | 33.5420 | 31.8182 | **-1.724 dB** (-1.706 dB on the 8 held-out images) |

## Gate 2 — hybrid path for the entropy model: PASS

```bash
python scripts/rdc/aimet/hybrid_entropy.py   # -> results/rdc/aimet/gate2_hybrid_entropy.json
```

One QuantizationSimModel per entropy net (h_a, h_mean_s, h_scale_s and the 10 x 3
cc_mean / cc_scale / lrp transforms: 33 sims, 165 weights), swapped into the codec and
calibrated together over its forward pass (16 Kodak images, W8 per-channel symmetric,
A8 during calibration). The quantized weights are then copied back into the plain fp32
nets, and the RDC sweep's own `evaluate()` measures rate and distortion. compress() never
runs inside a sim. The factorized density of the entropy bottleneck is left in fp32 by
both this path and the in-house sweep.

| | bpp | psnr |
|---|---|---|
| fp32 | 0.400974 | 33.5420 |
| sim W8A8 (forward, likelihood) | 0.440428 | 33.4908 |
| sim W8 only | 0.403024 | 33.5455 |
| **materialized (hybrid)** | **0.403024** | **33.5455** |
| in-house `entropy/w8/pc/minmax` | 0.402341 | 33.5417 |

- materialized vs weight-only sim: 24/24 bpp identical, max |dPSNR| 3.2e-06 dB
  (below the evaluator's own float32 noise).
- all 165 materialized weights hold <= 256 distinct values per output channel.
- the rate moves: +0.0021 bpp (+0.51 %) against fp32.
- real coding on the materialized model (kodim01): compress()/decompress() run. That is
  all this check establishes. Real-coding rate is not compared with the likelihood rate:
  this codec's compress() is not deterministic (two calls on the same image and model give
  different sizes), so the rate axis comes from the likelihood throughout.

Limit of the hybrid path: activation encodings do not survive materialization, so it
measures **weight-only** quantization of the entropy model (the in-house sweep's
convention, act_bits = 32). Activation quantization of the entropy model is only visible
inside the sim (forward with likelihood rate), where A8 costs +9.8 % bpp. That is a
measured finding about this sim, not an axis of the sweep: the sweep is weight-only.

Encodings, when needed, are read with `sim.save_encodings_to_json()`. `sim.export()` and
the ONNX path are not used.

## Step 1 — `g_s`, weights only (A32)

```bash
python scripts/rdc/aimet/gs_weight_only.py   # -> results/rdc/aimet/gs_weight_only.json
```

Kodak, D10. Every variant: 46 param quantizers, 0 activation quantizers (counted with
`named_quantizers()`), dbpp = 0 on 24 of 24 images. ConvTranspose2d channel axis: 1, as
in-house.

| variant (min_max) | dPSNR vs fp32 | in-house same granularity | AIMET - in-house |
|---|---|---|---|
| per-channel, symmetric (AIMET default) | -0.1302 dB | -0.1075 dB | -0.0227 dB |
| per-channel, asymmetric | -0.1075 dB | -0.1075 dB | -3.0e-06 dB |
| per-tensor, symmetric | -1.0097 dB | -1.3170 dB | +0.3073 dB |
| per-tensor, asymmetric | -1.3171 dB | -1.3170 dB | -5.0e-05 dB |

Of the -1.724 dB of Gate 1 (W8A8), the weights account for -0.130 dB; the rest is
attributed to the A8 activations (not checked for additivity).

## Step 2 — entropy model at W8, like for like

```bash
python scripts/rdc/aimet/entropy_like_for_like.py   # -> results/rdc/aimet/entropy_like_for_like.json
```

- Module sets: 165 weights in AIMET, 165 in-house, intersection 165, no difference either
  way; AIMET quantizes no non-weight parameter.
- The entropy model has no ConvTranspose2d (`h_mean_s` / `h_scale_s` upsample with
  sub-pixel convolution), so the channel axis cannot explain the gap.
- The gap (+0.51 % vs +0.34 % bpp) is symmetry: AIMET symmetric +0.509 %, AIMET
  asymmetric +0.342 %, in-house (asymmetric) +0.341 %. Asymmetric AIMET vs in-house:
  dbpp +4.1e-06, dPSNR +6.0e-04 dB.

## Steps 3-4 — AIMET sweep on Kodak

```bash
python scripts/rdc/aimet/sweep_aimet.py --probe   # cost per (block, scheme), projection
python scripts/rdc/aimet/sweep_aimet.py           # -> results/rdc/cells_aimet/kodak__<rate>.json
```

445 configurations per rate point: 7 uniform scopes (g_s, g_a, transforms, hyper, context,
entropy, all) x {8,6,4,3,2} bits x {pc, pt} x 3 schemes (`min_max`,
`post_training_percentile` at 99.9 via `set_percentile_value`, `post_training_tf_enhanced`)
= 210; mixed 4 blocks x {32,8,6,4} per-channel min_max = 234 after dedup; plus fp32.
Weights symmetric, act_bits = 32. Three rate points (D01, D10, D13), 24 images, about
21 min per cell. Self-test: g_s-only dbpp = 0 exact on 30 of 30 configurations in each
cell (90 of 90). The fp32 point of each cell is bpp-identical to `results/rdc/cells_env_aimet/`.

## Which part of the in-house quantizer depends on the environment

```bash
python scripts/rdc/aimet/env_grid_check.py dump --out results/rdc/aimet/grids_<env>.json   # in each env
python scripts/rdc/aimet/env_grid_check.py compare results/rdc/aimet/grids_stanh.json \
    results/rdc/aimet/grids_aimet.json                  # -> results/rdc/aimet/env_grid_check.json
```

`minmax` grids are bit-identical across the two envs (6 of 6 configurations), `percentile`
grids are not (0 of 6): `torch.quantile` on GPU changed between torch versions.
