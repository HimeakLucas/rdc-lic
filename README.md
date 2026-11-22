# RDC analysis of a learned image codec under model quantization

One learned image codec, many quantization configurations of its network, and the
question of which configuration is best for which application.

Every configuration is measured on the same dataset and becomes a point (or, over
several rate points, a curve) in rate-distortion-complexity space:

- **R** — rate, bits per pixel
- **D** — distortion, MSE on 8-bit RGB
- **C** — decoder complexity, bit operations per pixel (MACs x weight bits x activation bits)

An application is a pair of weights (lambda, gamma) in the cost `J = D + lambda*R + gamma*C`.
The output is the map of the winning configuration over the (lambda, gamma) plane,
following de Queiroz et al., *Rate-Distortion-Complexity Analysis of Parametric Video
Codecs*, ICIP 2026 — applied here to many configurations of one image codec instead of
many video codecs.

The codec is WACNN (Zou et al., CVPR 2022) with the STanH quantizer, frozen. Nothing is
trained. `src/` is the codec code from the [STanH](https://github.com/EIDOSLAB/STanH) fork.

## Layout

```
src/                  codec (WACNN + STanH)
models/               anchor checkpoint (not versioned) and STanH derivations (rate points)
datasets/kodak/       evaluation images (not versioned)
scripts/rdc/          sweeps, cost model and map
scripts/rdc/aimet/    AIMET-based quantization (see SETUP.md there)
results/rdc/cells_wa/ one JSON per rate point: every configuration measured on Kodak
results/rdc/mapa_wa/  winners maps derived from the cells
```

## Run

```bash
export PYTHONPATH=src
export PATH="$HOME/miniconda3/envs/aimet/bin:$PATH"   # env described in scripts/rdc/aimet/SETUP.md

bash scripts/rdc/aimet/run_wa_all.sh     # the whole sweep: weights + activations, 5 rate points (resumable, hours of GPU)
bash scripts/rdc/make_maps.sh            # winners maps and figures from the cells on disk
```
