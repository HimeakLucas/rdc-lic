"""Validation gates for the AIMET environment.

Gate 0 - numerical parity. Rebuild the fp32 point that the `stanh` env measured
         (Kodak, D10-A040, likelihood rate, padding to 64) and compare: dbpp must
         be exactly 0, |dPSNR| <= 1e-4 dB. It fails in the `aimet` env (torch and
         cuDNN differ), which is a change of environment, not of method; the
         `aimet` env is the measuring stick from then on.
Gate 1 - AIMET alive on the real model. QuantizationSimModel wraps g_s only,
         W8A8, encodings computed on the first --calib images. Compared against
         the fp32 point of THIS env. g_s runs after the arithmetic decoder, so it
         cannot move the rate; the gate is read on distortion only (the bpp is
         still recorded as a check).

    export PYTHONPATH=src
    python scripts/rdc/aimet/env_gates.py
"""
import argparse
import glob
import json
import math
import os
import platform
import sys

import torch
from compressai.ops import compute_padding
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, build_anchor_model  # noqa: E402

DERIV = "models/original_paper/STanH/derivations"
REFERENCE = "results/rdc/cells/kodak__D10-A040.json"
PSNR_TOL = 1e-4


def load_images(path, device):
    EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(EXTS))
    tf = transforms.ToTensor()
    return files, [tf(Image.open(f).convert("RGB")).unsqueeze(0).to(device) for f in files]


def evaluate(model, images):
    """Same arithmetic as the sweep that produced the reference cell."""
    bpps, psnrs, mses = [], [], []
    for x in images:
        pad, unpad = compute_padding(x.size(2), x.size(3), min_div=2 ** 6)
        with torch.no_grad():
            xp = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            out = model(xp, training=False, stanh_level=0)
            npx = x.size(0) * x.size(2) * x.size(3)
            bpp = sum((torch.log(l).sum() / (-math.log(2) * npx))
                      for l in out["likelihoods"].values()).item()
            xh = torch.nn.functional.pad(out["x_hat"], unpad).clamp_(0., 1.)
            org = (x * 255).clamp(0, 255).round()
            rec = (xh * 255).clamp(0, 255).round()
            mse = (org - rec).pow(2).mean().item()
            psnr = 10 * math.log10(255.0 ** 2 / mse) if mse > 0 else 100.0
        bpps.append(bpp); psnrs.append(psnr); mses.append(mse)
    n = len(bpps)
    return {"bpp": sum(bpps) / n, "psnr": sum(psnrs) / n, "mse": sum(mses) / n,
            "per_image": {"bpp": bpps, "psnr": psnrs, "mse": mses}}


def mean(xs):
    return sum(xs) / len(xs)


def gate0(model, images, files):
    ref_cell = json.load(open(REFERENCE))
    ref = next(p for p in ref_cell["points"] if p["name"] == "fp32")
    assert [os.path.basename(f) for f in files] == ref_cell["files"], "image list differs"
    r = evaluate(model, images)
    d_bpp_img = [a - b for a, b in zip(r["per_image"]["bpp"], ref["per_image"]["bpp"])]
    d_psnr_img = [a - b for a, b in zip(r["per_image"]["psnr"], ref["per_image"]["psnr"])]
    res = {
        "reference": REFERENCE,
        "measured": {k: r[k] for k in ("bpp", "psnr", "mse")},
        "expected": {k: ref[k] for k in ("bpp", "psnr", "mse")},
        "d_bpp": r["bpp"] - ref["bpp"],
        "d_psnr": r["psnr"] - ref["psnr"],
        "d_mse": r["mse"] - ref["mse"],
        "max_abs_d_bpp_per_image": max(abs(d) for d in d_bpp_img),
        "n_images_bpp_bit_identical": sum(d == 0 for d in d_bpp_img),
        "max_abs_d_psnr_per_image": max(abs(d) for d in d_psnr_img),
        "per_image": r["per_image"],
    }
    res["pass"] = res["d_bpp"] == 0 and abs(res["d_psnr"]) <= PSNR_TOL
    return res, r


def gate1(model, images, n_calib, fp32):
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme
    from quant_defs import drop_gdn_param_quantizers

    # g_s input: y_hat of the first padded image, shape (1, M, H/16, W/16)
    pad, _ = compute_padding(images[0].size(2), images[0].size(3), min_div=2 ** 6)
    xp = torch.nn.functional.pad(images[0], pad, mode="constant", value=0)
    captured = {}
    h = model.g_s.register_forward_pre_hook(lambda m, inp: captured.setdefault("y", inp[0].detach()))
    with torch.no_grad():
        model(xp, training=False, stanh_level=0)
    h.remove()

    g_s_fp32 = model.g_s
    sim = QuantizationSimModel(g_s_fp32, dummy_input=captured["y"],
                               quant_scheme=QuantScheme.min_max,
                               default_param_bw=8, default_output_bw=8)
    n_gdn_dropped = drop_gdn_param_quantizers(sim.model)
    model.g_s = sim.model

    def calibrate(_sim_model, _args):
        # full codec forward so g_s sees the real y_hat distribution
        for x in images[:n_calib]:
            p, _ = compute_padding(x.size(2), x.size(3), min_div=2 ** 6)
            model(torch.nn.functional.pad(x, p, mode="constant", value=0),
                  training=False, stanh_level=0)

    with torch.no_grad():
        sim.compute_encodings(calibrate, None)
    r = evaluate(model, images)
    model.g_s = g_s_fp32

    held = slice(n_calib, None)
    res = {
        "scope": "g_s", "param_bw": 8, "output_bw": 8,
        "quant_scheme": "min_max",
        "n_calibration_images": n_calib,
        "measured": {k: r[k] for k in ("bpp", "psnr", "mse")},
        "d_bpp_vs_fp32": r["bpp"] - fp32["bpp"],
        "max_abs_d_bpp_per_image": max(abs(a - b) for a, b in
                                       zip(r["per_image"]["bpp"], fp32["per_image"]["bpp"])),
        "d_psnr_vs_fp32_all": r["psnr"] - fp32["psnr"],
        "d_psnr_vs_fp32_heldout": mean(r["per_image"]["psnr"][held]) - mean(fp32["per_image"]["psnr"][held]),
        "n_heldout_images": len(images) - n_calib,
        "n_gdn_param_quantizers_dropped": n_gdn_dropped,
        "quantized_param_names": sorted(f"{mn}.{pn}" for mn, m in sim.model.named_modules()
                                        for pn, q in getattr(m, "param_quantizers", {}).items()
                                        if q is not None),
        "n_quantizers": {"param": sum(1 for _ in _iter_param_quantizers(sim.model)),
                         "output": sum(1 for _ in _iter_output_quantizers(sim.model))},
        "per_image": r["per_image"],
    }
    return res


def _iter_param_quantizers(m):
    for mod in m.modules():
        for q in getattr(mod, "param_quantizers", {}).values():
            if q is not None:
                yield q


def _iter_output_quantizers(m):
    for mod in m.modules():
        for q in getattr(mod, "output_quantizers", []) or []:
            if q is not None:
                yield q


def _aimet_version():
    try:
        import aimet_torch
        return aimet_torch.__version__
    except ImportError:          # Gate 0 also runs in the reference env, which has no AIMET
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/kodak")
    ap.add_argument("--rate", default="D10-A040")
    ap.add_argument("--calib", type=int, default=16, help="Images used for compute_encodings.")
    ap.add_argument("--out", default="results/rdc/aimet/env_gates.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    model = build_anchor_model(ANCHOR, args.device)
    ck = torch.load(os.path.join(DERIV, f"{args.rate}.pth.tar"),
                    map_location=args.device, weights_only=False)
    model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
    model.update(device=torch.device(args.device))
    files, images = load_images(args.dataset, args.device)

    g0, fp32 = gate0(model, images, files)
    print(f"Gate 0: bpp {g0['measured']['bpp']!r} (d {g0['d_bpp']:+.3e}, "
          f"{g0['n_images_bpp_bit_identical']}/{len(images)} images bit-identical) | "
          f"psnr {g0['measured']['psnr']!r} (d {g0['d_psnr']:+.3e}) -> "
          f"{'PASS' if g0['pass'] else 'FAIL'}", flush=True)
    out = {"env": {"python": platform.python_version(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "aimet_torch": _aimet_version(),
                   "gpu": torch.cuda.get_device_name(0)},
           "dataset": args.dataset, "rate_point": args.rate, "anchor": ANCHOR,
           "rate_measure": "likelihood_estimate", "gate0": g0}

    if not g0["pass"]:
        print("Gate 0 fails: environment change. Gate 1 compares against this env's fp32.")
    g1 = gate1(model, images, args.calib, fp32)
    out["gate1"] = g1
    print(f"Gate 1: g_s W8A8 psnr {g1['measured']['psnr']:.4f} "
          f"(d {g1['d_psnr_vs_fp32_all']:+.4f} dB all, {g1['d_psnr_vs_fp32_heldout']:+.4f} dB "
          f"on {g1['n_heldout_images']} held-out) | dbpp {g1['d_bpp_vs_fp32']:+.3e}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
