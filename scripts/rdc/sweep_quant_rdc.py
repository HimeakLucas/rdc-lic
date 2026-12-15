"""Sweep weight-quantization configurations and emit an RDC point cloud.

Each configuration is one point (R, D, C):
  R  bits per pixel        - real coding with --real_coding, otherwise the
                             likelihood estimate (fast, and it still reacts to
                             the entropy model's weights, which is the coupling
                             that matters here)
  D  mean squared error    - MSE, not PSNR: the RDC cost treats all three axes
                             alike, and averaging PSNR is not averaging MSE
  C  BOPs per pixel        - sum_i MACs_i * weight_bits_i * act_bits, decoder
                             side only. kMAC/pixel cannot see precision, so it
                             would place every configuration at the same C.

Usage:
    export PYTHONPATH=src
    python scripts/rdc/sweep_quant_rdc.py --limit 8 --out results/rdc/cloud_kodak.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision import transforms

sys.path.insert(0, os.path.dirname(__file__))
from codec_cost import (ANCHOR, block_of, build_anchor_model,  # noqa: E402
                        mse_from_psnr, profile_macs_forward)
from weight_quant import apply_quantization, restore_weights, snapshot_weights  # noqa: E402

# Block subsets worth separating, taken from the block partition the project
# already uses for its adaptation study.
SCOPES = {
    "g_s":        ["g_s"],
    "g_a":        ["g_a"],
    "transforms": ["g_a", "g_s"],
    "entropy":    ["hyper", "context"],
    "all":        ["g_a", "g_s", "hyper", "context"],
}
BITS = [8, 6, 4, 3, 2]


def read_image(fp):
    return transforms.ToTensor()(Image.open(fp).convert("RGB"))


def evaluate(model, images, device, real_coding=False, stanh_level=0):
    bpps, psnrs, mssims, mses = [], [], [], []
    for x in images:
        with torch.no_grad():
            if real_coding:
                data = model.compress(x, stanh_level=stanh_level)
                out = model.decompress(data, stanh_level=stanh_level)
                npx = x.size(0) * x.size(2) * x.size(3)
                bpp = (len(data["strings"][0]) * 8.0) / npx + sum(
                    (len(data["strings"][1][i]) * 8.0) / npx
                    for i in range(len(data["strings"][1])))
            else:
                out = model(x, training=False, stanh_level=stanh_level)
                npx = x.size(0) * x.size(2) * x.size(3)
                bpp = sum((torch.log(l).sum() / (-math.log(2) * npx))
                          for l in out["likelihoods"].values()).item()
            xh = out["x_hat"].clamp_(0., 1.)
            org = (x * 255).clamp(0, 255).round()
            rec = (xh * 255).clamp(0, 255).round()
            mse = (org - rec).pow(2).mean().item()
            # a diverged configuration can produce a constant image; keep it finite
            psnr = 10 * math.log10(255.0 ** 2 / mse) if mse > 0 else 100.0
            mssim = ms_ssim(org, rec, data_range=255).item()
        bpps.append(bpp); psnrs.append(psnr); mses.append(mse)
        mssims.append(-10 * math.log10(max(1 - mssim, 1e-10)))
    n = len(bpps)
    return {
        "bpp": sum(bpps) / n, "psnr": sum(psnrs) / n,
        "mse": sum(mses) / n, "ms-ssim": sum(mssims) / n,
        "per_image": {"bpp": bpps, "psnr": psnrs, "mse": mses, "ms-ssim": mssims},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default=ANCHOR)
    ap.add_argument("--dataset", default="datasets/kodak")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--derivation", default="models/original_paper/STanH/derivations/D10-A040.pth.tar",
                    help="STanH derivation to pin the operating point; '' keeps the anchor default (=D01).")
    ap.add_argument("--act_bits", type=int, default=32,
                    help="Activations are left in fp32 in this first pass; the C axis charges this.")
    ap.add_argument("--real_coding", action="store_true")
    ap.add_argument("--out", default="results/rdc/cloud_kodak.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = sorted(f for f in glob.glob(os.path.join(args.dataset, "*"))
                   if f.lower().endswith(EXTS))[:args.limit]
    print(f"{len(files)} images from {args.dataset}")

    model = build_anchor_model(args.anchor, args.device)
    if args.derivation:
        ck = torch.load(args.derivation, map_location=args.device, weights_only=False)
        model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
        model.update(device=torch.device(args.device))
        print(f"operating point: {os.path.basename(args.derivation)}")
    images = [read_image(f).unsqueeze(0).to(args.device) for f in files]
    npx = images[0].size(2) * images[0].size(3)

    enc_macs, dec_macs = profile_macs_forward(model, images[0])
    tot_dec = sum(dec_macs.values())
    print(f"decoder {tot_dec/npx/1e3:.1f} kMAC/px | encoder {sum(enc_macs.values())/npx/1e3:.1f} kMAC/px")

    snap = snapshot_weights(model)
    points = []

    def record(name, scope, bits, per_channel, mode, touched):
        t0 = time.time()
        r = evaluate(model, images, args.device, args.real_coding)
        wbits = lambda n: touched.get(n, 32)
        bops = sum(m * wbits(n) * args.act_bits for n, m in dec_macs.items()) / npx
        avg_w = sum(m * wbits(n) for n, m in dec_macs.items()) / tot_dec
        r.update({"name": name, "scope": scope, "bits": bits,
                  "per_channel": per_channel, "mode": mode,
                  "bops_px_dec": bops, "kmac_px_dec": tot_dec / npx / 1e3,
                  "avg_wbits_dec": avg_w, "n_modules_quantized": len(touched),
                  "seconds": time.time() - t0})
        points.append(r)
        print(f"  {name:38s} bpp {r['bpp']:.4f}  psnr {r['psnr']:6.2f}  "
              f"mse {r['mse']:8.2f}  avg_wbits {avg_w:5.2f}  ({r['seconds']:.1f}s)")

    print("\nbaseline")
    record("fp32", [], 32, None, None, {})

    print("\nsweep")
    for scope_name, blocks in SCOPES.items():
        for bits in BITS:
            for per_channel in (True, False):
                for mode in ("minmax", "percentile"):
                    restore_weights(model, snap)
                    touched = apply_quantization(model, block_of, blocks, bits,
                                                 per_channel=per_channel, mode=mode)
                    gran = "pc" if per_channel else "pt"
                    record(f"{scope_name}/w{bits}/{gran}/{mode}", blocks, bits,
                           per_channel, mode, touched)
    restore_weights(model, snap)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({
            "anchor": args.anchor, "derivation": args.derivation, "dataset": args.dataset,
            "files": [os.path.basename(f) for f in files],
            "rate_measure": "real_coding" if args.real_coding else "likelihood_estimate",
            "act_bits": args.act_bits, "stanh_level": 0,
            "macs": {"decoder_total": tot_dec, "encoder_total": sum(enc_macs.values()),
                     "pixels": npx, "by_module_decoder": dec_macs},
            "points": points,
        }, fh, indent=1)
    print(f"\n{len(points)} points -> {args.out}")


if __name__ == "__main__":
    main()
