"""Overnight sweep: the RDC point cloud across every corpus and rate point.

One cell = (corpus, rate point). Each cell writes its own JSON as soon as it
finishes, and an existing file is skipped, so an interrupted run resumes where
it stopped and a single failing corpus never costs the whole night.

The configuration space has two halves:
  uniform  - one bit-width applied to a block subset, over both granularities
             and both calibration schemes (the 19/10 grid)
  mixed    - every block at its own bit-width. The blocks do not share a failure
             mode (g_s moves distortion only, the entropy model moves rate), so
             the vertices of the hull are expected to be mixed, not uniform.

    export PYTHONPATH=src
    python scripts/rdc/sweep_all_corpora.py --limit 24
"""
import argparse
import glob
import itertools
import json
import math
import os
import platform
import sys
import time
import traceback

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision import transforms

sys.path.insert(0, os.path.dirname(__file__))
from codec_cost import ANCHOR, block_of, build_anchor_model, profile_macs_forward  # noqa: E402
from weight_quant import apply_mixed, restore_weights, snapshot_weights  # noqa: E402

BLOCKS = ["g_a", "g_s", "hyper", "context"]
DERIV = "models/original_paper/STanH/derivations"

# Canonical evaluation corpora. The three groupable domains use the disjoint
# samples the project settled on; the other three have no auditable grouping.
CORPORA = {
    "kodak":     "datasets/kodak",
    "xray":      "datasets/xrays/test/sample_eval_disjoint",
    "oct":       "datasets/oct/test/sample_eval_disjoint_v2",
    "retina":    "datasets/retina/test/sample_eval_disjoint",
    "documents": "datasets/documents/test/sample_eval",
    "dior":      "datasets/dior/test/sample_eval",
    "rico":      "datasets/rico/test/sample_eval",
}
RATES = ["D01-A040", "D10-A040", "D13-A040"]       # low / mid / high
UNIFORM_SCOPES = {
    "g_s": ["g_s"], "g_a": ["g_a"], "transforms": ["g_a", "g_s"],
    "entropy": ["hyper", "context"], "all": BLOCKS,
}
UNIFORM_BITS = [8, 6, 4, 3, 2]
MIXED_BITS = [32, 8, 6, 4]


def build_configs():
    """Every configuration as (name, bits-per-block, per_channel, mode), deduplicated."""
    seen, out = {}, []

    def add(name, bits, pc, mode):
        key = (tuple(bits[b] for b in BLOCKS), pc, mode)
        if all(v >= 32 for v in bits.values()):
            key = ("fp32",)                      # calibration is irrelevant with nothing quantized
        if key in seen:
            return
        seen[key] = name
        out.append({"name": name, "bits": dict(bits), "per_channel": pc, "mode": mode})

    add("fp32", {b: 32 for b in BLOCKS}, True, "minmax")
    for scope, blocks in UNIFORM_SCOPES.items():
        for w in UNIFORM_BITS:
            for pc in (True, False):
                for mode in ("minmax", "percentile"):
                    bits = {b: (w if b in blocks else 32) for b in BLOCKS}
                    add(f"{scope}/w{w}/{'pc' if pc else 'pt'}/{mode}", bits, pc, mode)
    for combo in itertools.product(MIXED_BITS, repeat=len(BLOCKS)):
        bits = dict(zip(BLOCKS, combo))
        tag = "-".join(f"{b}{bits[b]}" for b in BLOCKS)
        add(f"mix/{tag}/pc/minmax", bits, True, "minmax")
    return out


def read_image(fp):
    return transforms.ToTensor()(Image.open(fp).convert("RGB"))


def load_corpus(path, limit, device):
    EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                   if f.lower().endswith(EXTS))[:limit]
    if not files:
        raise FileNotFoundError(f"no images in {path}")
    return files, [read_image(f).unsqueeze(0).to(device) for f in files]


def evaluate(model, images, pads):
    bpps, psnrs, mssims, mses = [], [], [], []
    for x, (pad, unpad) in zip(images, pads):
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
            mssim = ms_ssim(org, rec, data_range=255).item()
        bpps.append(bpp); psnrs.append(psnr); mses.append(mse)
        mssims.append(-10 * math.log10(max(1 - mssim, 1e-10)))
    n = len(bpps)
    return {"bpp": sum(bpps) / n, "psnr": sum(psnrs) / n, "mse": sum(mses) / n,
            "ms-ssim": sum(mssims) / n,
            "per_image": {"bpp": bpps, "psnr": psnrs, "mse": mses, "ms-ssim": mssims}}


def provenance():
    """Software that produced the cell: a torch/cuDNN change moves the rate axis."""
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def run_cell(model, snap, configs, corpus, rate, files, images, pads,
             dec_macs, tot_dec, npx_mean, act_bits, out_path):
    points = []
    t_cell = time.time()
    for k, cfg in enumerate(configs):
        restore_weights(model, snap)
        touched = apply_mixed(model, block_of, cfg["bits"],
                              per_channel=cfg["per_channel"], mode=cfg["mode"])
        r = evaluate(model, images, pads)
        wbits = lambda n: touched.get(n, 32)
        r.update({
            "name": cfg["name"], "bits": cfg["bits"],
            "per_channel": cfg["per_channel"], "mode": cfg["mode"],
            "bops_px_dec": sum(m * wbits(n) * act_bits for n, m in dec_macs.items()) / npx_mean,
            "kmac_px_dec": tot_dec / npx_mean / 1e3,
            "avg_wbits_dec": sum(m * wbits(n) for n, m in dec_macs.items()) / tot_dec,
            "n_modules_quantized": len(touched),
        })
        points.append(r)
        if (k + 1) % 50 == 0:
            el = time.time() - t_cell
            print(f"    {k+1}/{len(configs)}  {el:.0f}s elapsed, "
                  f"~{el/(k+1)*(len(configs)-k-1):.0f}s left", flush=True)
    restore_weights(model, snap)
    with open(out_path, "w") as fh:
        json.dump({"corpus": corpus, "dataset_path": CORPORA[corpus], "rate_point": rate,
                   "anchor": ANCHOR, "rate_measure": "likelihood_estimate",
                   "act_bits": act_bits, "files": [os.path.basename(f) for f in files],
                   "macs": {"decoder_total": tot_dec, "pixels_mean": npx_mean,
                            "by_module_decoder": dec_macs},
                   "provenance": provenance(),
                   "points": points}, fh, indent=1)
    print(f"  -> {out_path}  ({len(points)} points, {time.time()-t_cell:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--act_bits", type=int, default=32)
    ap.add_argument("--out_dir", default="results/rdc/cells")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--rates", default=",".join(RATES))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    configs = build_configs()
    corpora = [c for c in args.corpora.split(",") if c]
    rates = [r for r in args.rates.split(",") if r]
    print(f"{len(configs)} configurations x {len(corpora)} corpora x {len(rates)} rate points "
          f"= {len(configs)*len(corpora)*len(rates)} measurements\n", flush=True)

    model = build_anchor_model(ANCHOR, args.device)
    snap = snapshot_weights(model)

    for corpus in corpora:
        try:
            files, images = load_corpus(CORPORA[corpus], args.limit, args.device)
        except Exception:
            print(f"[skip] {corpus}: {traceback.format_exc(limit=1)}", flush=True)
            continue
        # every domain is padded to a multiple of 64, the project-wide invariant
        from compressai.ops import compute_padding
        pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
        npx_mean = sum(x.size(2) * x.size(3) for x in images) / len(images)
        print(f"[{corpus}] {len(files)} images, mean {npx_mean/1e3:.0f} kpx", flush=True)

        for rate in rates:
            out_path = os.path.join(args.out_dir, f"{corpus}__{rate}.json")
            if os.path.exists(out_path):
                print(f"  [have] {os.path.basename(out_path)}", flush=True)
                continue
            try:
                restore_weights(model, snap)
                ck = torch.load(os.path.join(DERIV, f"{rate}.pth.tar"),
                                map_location=args.device, weights_only=False)
                model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
                model.update(device=torch.device(args.device))
                xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
                _enc, dec_macs = profile_macs_forward(model, xp)
                tot_dec = sum(dec_macs.values())
                print(f"  [{corpus} / {rate}] decoder {tot_dec/npx_mean/1e3:.0f} kMAC/px", flush=True)
                run_cell(model, snap, configs, corpus, rate, files, images, pads,
                         dec_macs, tot_dec, npx_mean, args.act_bits, out_path)
            except Exception:
                print(f"[fail] {corpus}/{rate}:\n{traceback.format_exc()}", flush=True)
                torch.cuda.empty_cache()
        del images
        torch.cuda.empty_cache()
    print("\nall cells done", flush=True)


if __name__ == "__main__":
    main()
