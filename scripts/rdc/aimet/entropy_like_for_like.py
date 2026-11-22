"""Entropy model (hyper + context) at W8: AIMET against the in-house quantizer, like for like.

Three things, in order:
  1. module sets - the weights AIMET quantizes and the ones weight_quant.apply_mixed
     touches in the same scope, with both set differences;
  2. channel axis - the per-channel axis of every ConvTranspose2d weight, in AIMET's
     quantizer shape and in the in-house convention (dim 1 = output channels);
  3. like for like - both restricted to the intersection of the two sets, both
     per-channel, min-max, at each symmetry AIMET offers; the in-house quantizer is
     asymmetric, so the asymmetric AIMET run is the matched one.

    export PYTHONPATH=src
    python scripts/rdc/aimet/entropy_like_for_like.py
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
from weight_quant import QUANTIZABLE, apply_mixed, restore_weights, snapshot_weights  # noqa: E402
from aimet_quant import apply_aimet, capture_inputs, nets_by_block  # noqa: E402

DERIV = "models/original_paper/STanH/derivations"
SCOPE = {"hyper": 8, "context": 8}


def keep_only(model, snap, names):
    """Undo the quantization of every quantizable weight outside `names`."""
    with torch.no_grad():
        for n, m in model.named_modules():
            if isinstance(m, QUANTIZABLE) and n not in names:
                m.weight.copy_(snap[n].to(m.weight.device))


def gap(a, b):
    return {"d_bpp": a["bpp"] - b["bpp"], "d_psnr": a["psnr"] - b["psnr"],
            "rel_d_bpp": (a["bpp"] - b["bpp"]) / b["bpp"],
            "max_abs_d_bpp_per_image": max(abs(x - y) for x, y in zip(a["per_image"]["bpp"], b["per_image"]["bpp"])),
            "max_abs_d_psnr_per_image": max(abs(x - y) for x, y in zip(a["per_image"]["psnr"], b["per_image"]["psnr"]))}


def brief(r):
    return {k: r[k] for k in ("bpp", "psnr", "mse")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/kodak")
    ap.add_argument("--rate", default="D10-A040")
    ap.add_argument("--out", default="results/rdc/aimet/entropy_like_for_like.json")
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
    xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
    nets = nets_by_block(model)
    dummies = capture_inputs(model, nets["hyper"] + nets["context"], xp)
    fp32 = evaluate(model, images, pads)

    # 1. module sets
    restore_weights(model, snap)
    house_set = set(apply_mixed(model, block_of, SCOPE, per_channel=True, mode="minmax"))
    restore_weights(model, snap)
    touched, inv = apply_aimet(model, block_of, SCOPE, dummies, per_channel=True, scheme="min_max", symmetric=True)
    aimet_set = set(touched)
    restore_weights(model, snap)
    inter = aimet_set & house_set
    sets = {"n_aimet": len(aimet_set), "n_in_house": len(house_set), "n_intersection": len(inter),
            "aimet_only": sorted(aimet_set - house_set), "in_house_only": sorted(house_set - aimet_set),
            "n_aimet_param_quantizers": inv["n_param_quantizers"],
            "aimet_non_weight_params": sorted(k for k, v in inv["params"].items() if v["param"] != "weight"),
            "names_aimet": sorted(aimet_set), "names_in_house": sorted(house_set)}
    print(f"sets: AIMET {len(aimet_set)}, in-house {len(house_set)}, intersection {len(inter)}; "
          f"AIMET-only {sets['aimet_only']}; in-house-only {sets['in_house_only']}", flush=True)

    # 2. channel axis of ConvTranspose2d weights
    convt = sorted(n for n in inter if isinstance(model.get_submodule(n), torch.nn.ConvTranspose2d))
    axes = {n: [i for i, d in enumerate(inv["params"][n]["shape"]) if d > 1] for n in convt}
    axis = {"n_convtranspose": len(convt), "aimet_axes": sorted({tuple(a) for a in axes.values()}),
            "in_house_axis": [1], "per_module": axes,
            "weight_shapes": {n: inv["params"][n]["weight_shape"] for n in convt}}
    print(f"ConvTranspose2d: {len(convt)} modules, AIMET channel axes {axis['aimet_axes']}, in-house [1]", flush=True)

    # 3. like for like on the intersection
    runs = {}
    restore_weights(model, snap)
    apply_mixed(model, block_of, SCOPE, per_channel=True, mode="minmax")
    keep_only(model, snap, inter)
    runs["in_house_pc_minmax_asym"] = evaluate(model, images, pads)
    for sym in (False, True):
        restore_weights(model, snap)
        apply_aimet(model, block_of, SCOPE, dummies, per_channel=True, scheme="min_max", symmetric=sym)
        keep_only(model, snap, inter)
        runs[f"aimet_pc_minmax_{'sym' if sym else 'asym'}"] = evaluate(model, images, pads)
    restore_weights(model, snap)

    ref = runs["in_house_pc_minmax_asym"]
    out_runs = {}
    for k, r in runs.items():
        out_runs[k] = {**brief(r), "vs_fp32": gap(r, fp32), "vs_in_house": gap(r, ref), "per_image": r["per_image"]}
        print(f"{k:28s} bpp {r['bpp']:.6f} ({(r['bpp']/fp32['bpp']-1)*100:+.3f}% vs fp32)  "
              f"psnr {r['psnr']:.4f} ({r['psnr']-fp32['psnr']:+.4f})  | vs in-house: "
              f"dbpp {r['bpp']-ref['bpp']:+.3e}  dPSNR {r['psnr']-ref['psnr']:+.3e}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"provenance": {"python": platform.python_version(), "torch": torch.__version__,
                                  "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                  "aimet_torch": aimet_torch.__version__},
                   "dataset": args.dataset, "rate_point": args.rate, "scope": SCOPE, "act_bits": 32,
                   "fp32": brief(fp32), "module_sets": sets, "convtranspose_axis": axis,
                   "like_for_like": out_runs}, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
