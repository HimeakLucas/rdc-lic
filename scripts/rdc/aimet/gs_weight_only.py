"""AIMET on g_s, weights only (A32): where did the W8A8 loss of Gate 1 come from?

Four variants of W8 on g_s (per-channel / per-tensor x symmetric / asymmetric,
min_max), each against the fp32 point of this env and against the in-house
quantizer's g_s/w8 points of the same env. Bench self-test: g_s cannot move the
rate, so any per-image dbpp != 0 is a bench defect and stops the run.

    export PYTHONPATH=src
    python scripts/rdc/aimet/gs_weight_only.py
"""
import argparse
import json
import os
import platform
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, block_of, build_anchor_model  # noqa: E402
from sweep_all_corpora import evaluate, load_corpus  # noqa: E402
from weight_quant import restore_weights, snapshot_weights  # noqa: E402
from aimet_quant import apply_aimet, capture_inputs, nets_by_block  # noqa: E402

DERIV = "models/original_paper/STanH/derivations"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/kodak")
    ap.add_argument("--rate", default="D10-A040")
    ap.add_argument("--in_house_cells", default="results/rdc/cells_env_aimet")
    ap.add_argument("--out", default="results/rdc/aimet/gs_weight_only.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import aimet_torch
    from compressai.ops import compute_padding
    model = build_anchor_model(ANCHOR, args.device)
    ck = torch.load(os.path.join(DERIV, f"{args.rate}.pth.tar"), map_location=args.device, weights_only=False)
    model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
    model.update(device=torch.device(args.device))
    files, images = load_corpus(args.dataset, 10 ** 6, args.device)
    pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
    snap = snapshot_weights(model)

    fp32 = evaluate(model, images, pads)
    print(f"fp32                bpp {fp32['bpp']!r}  psnr {fp32['psnr']!r}")
    xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
    dummies = capture_inputs(model, nets_by_block(model)["g_s"], xp)

    cell = {p["name"]: p for p in json.load(open(os.path.join(args.in_house_cells, f"kodak__{args.rate}.json")))["points"]}
    in_house = {k: {"psnr": cell[k]["psnr"], "bpp": cell[k]["bpp"]} for k in ("g_s/w8/pc/minmax", "g_s/w8/pt/minmax")}

    variants = []
    for pc in (True, False):
        for sym in (True, False):
            restore_weights(model, snap)
            touched, inv = apply_aimet(model, block_of, {"g_s": 8}, dummies, per_channel=pc,
                                       scheme="min_max", symmetric=sym)
            r = evaluate(model, images, pads)
            d_bpp = [a - b for a, b in zip(r["per_image"]["bpp"], fp32["per_image"]["bpp"])]
            n_zero = sum(d == 0 for d in d_bpp)
            shapes = {sum(d > 1 for d in v["shape"]) > 0 for v in inv["params"].values()}
            ih = in_house[f"g_s/w8/{'pc' if pc else 'pt'}/minmax"]
            v = {"per_channel": pc, "symmetric": sym, "n_param_quantizers": inv["n_param_quantizers"],
                 "n_act_quantizers": inv["n_act_quantizers"], "n_modules": len(touched),
                 "quantizer_is_per_channel": sorted(shapes),
                 # axis of the channel dimension of each ConvTranspose2d weight quantizer (none if per-tensor)
                 "convtranspose_axes": sorted({i for k, v in inv["params"].items()
                                               if isinstance(model.get_submodule(k), torch.nn.ConvTranspose2d)
                                               for i, d in enumerate(v["shape"]) if d > 1}),
                 "bpp": r["bpp"], "psnr": r["psnr"], "mse": r["mse"],
                 "n_images_dbpp_zero": n_zero, "n_images": len(images),
                 "d_psnr_vs_fp32": r["psnr"] - fp32["psnr"],
                 "in_house_comparable": f"g_s/w8/{'pc' if pc else 'pt'}/minmax (asymmetric)",
                 "d_psnr_vs_in_house": r["psnr"] - ih["psnr"],
                 "in_house_d_psnr_vs_fp32": ih["psnr"] - fp32["psnr"],
                 "per_image": r["per_image"]}
            variants.append(v)
            print(f"{'pc' if pc else 'pt'} {'sym ' if sym else 'asym'}  quantizers {v['n_param_quantizers']} param / "
                  f"{v['n_act_quantizers']} act | dbpp=0 on {n_zero} of {len(images)} | "
                  f"dPSNR vs fp32 {v['d_psnr_vs_fp32']:+.4f} dB | in-house {v['in_house_d_psnr_vs_fp32']:+.4f} dB | "
                  f"AIMET - in-house {v['d_psnr_vs_in_house']:+.4f} dB | per-channel {sorted(shapes)} "
                  f"ConvT axis {v['convtranspose_axes']}", flush=True)
            if n_zero != len(images):
                print("BENCH DEFECT: g_s moved the rate. Stopping.")
                break
        else:
            continue
        break
    restore_weights(model, snap)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"provenance": {"python": platform.python_version(), "torch": torch.__version__,
                                  "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                  "aimet_torch": aimet_torch.__version__},
                   "dataset": args.dataset, "rate_point": args.rate, "scope": "g_s", "param_bw": 8,
                   "act_bits": 32, "quant_scheme": "min_max", "fp32": {k: fp32[k] for k in ("bpp", "psnr", "mse")},
                   "variants": variants}, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
