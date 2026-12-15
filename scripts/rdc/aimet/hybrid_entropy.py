"""Gate 2 - hybrid AIMET path for the entropy model.

The entropy model (hyper + context) is the only part that moves the rate, and the
part QuantizationSimModel fits worst: the context transforms run in a 10-slice
autoregressive loop inside compress()/decompress(), and the entropy bottleneck
holds CDF buffers built by update(). So AIMET is never asked to run the codec:

  1. every entropy net (h_a, h_mean_s, h_scale_s and the per-slice cc_mean /
     cc_scale / lrp transforms) gets its own QuantizationSimModel, built on the
     input that net actually receives;
  2. the sims are swapped into the codec and calibrated together over its own
     forward pass;
  3. the quantized weights are materialized back into the plain fp32 nets;
  4. rate and distortion are measured with the RDC sweep's own evaluate().

Activation encodings are computed in step 2 but do not survive step 3: the
materialized model is weight-only, the same convention as the in-house sweep
(act_bits = 32). The entropy bottleneck's factorized density is not a Conv/Linear
and is left in fp32 by both paths.

Checks written to the JSON:
  materialization - the materialized model reproduces the weight-only sim
                    (activation quantizers removed) image by image;
  grid            - every materialized weight channel holds <= 2**bits values;
  rate moves      - the entropy model is quantized, so bpp must change;
  real coding     - compress()/decompress() run on the materialized model.

    export PYTHONPATH=src
    python scripts/rdc/aimet/hybrid_entropy.py
"""
import argparse
import contextlib
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, build_anchor_model  # noqa: E402
from sweep_all_corpora import evaluate, load_corpus  # noqa: E402

DERIV = "models/original_paper/STanH/derivations"


def entropy_nets(model):
    nets = ["h_a", "h_mean_s", "h_scale_s"]
    for k in ("cc_mean_transforms", "cc_scale_transforms", "lrp_transforms"):
        nets += [f"{k}.{i}" for i in range(model.num_slices)]
    return nets


def swap(model, name, new):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


def padded(x):
    from compressai.ops import compute_padding
    pad, _ = compute_padding(x.size(2), x.size(3), min_div=2 ** 6)
    return torch.nn.functional.pad(x, pad, mode="constant", value=0)


def capture_inputs(model, names, x):
    """First input each net receives during one codec forward pass."""
    got, handles = {}, []
    for n in names:
        handles.append(model.get_submodule(n).register_forward_pre_hook(
            lambda m, inp, n=n: got.setdefault(n, inp[0].detach().clone())))
    with torch.no_grad():
        model(padded(x), training=False, stanh_level=0)
    for h in handles:
        h.remove()
    return got


def strip_activation_quantizers(sim_model):
    for m in sim_model.modules():
        for attr in ("input_quantizers", "output_quantizers"):
            qs = getattr(m, attr, None)
            if qs is not None:
                for i in range(len(qs)):
                    qs[i] = None


def materialize(sim_model, fp32_net):
    """Copy every quantized parameter of the sim into the matching fp32 module."""
    report = []
    with torch.no_grad():
        for name, m in sim_model.named_modules():
            pq = getattr(m, "param_quantizers", None)
            if not pq:
                continue
            for pname, q in pq.items():
                if q is None:
                    continue
                wq = q(getattr(m, pname)).as_subclass(torch.Tensor)
                target = getattr(fp32_net.get_submodule(name), pname)
                changed = (wq != target).float().mean().item()
                target.copy_(wq)
                # values per output channel must fit on the 2**bits grid
                ch = 1 if isinstance(m, torch.nn.ConvTranspose2d) else 0
                flat = wq.transpose(0, ch).reshape(wq.shape[ch], -1)
                max_levels = max(torch.unique(r).numel() for r in flat)
                report.append({"param": f"{name}.{pname}" if name else pname,
                               "bitwidth": q.bitwidth, "symmetric": bool(q.symmetric),
                               "frac_values_changed": changed,
                               "max_distinct_values_per_channel": max_levels})
    return report


def nbytes(s):
    return len(s) if isinstance(s, (bytes, bytearray)) else sum(nbytes(t) for t in s)


def real_coding(model, x):
    with torch.no_grad():
        t = time.time()
        data = model.compress(padded(x), stanh_level=0)
        out = model.decompress(data, stanh_level=0)
        el = time.time() - t
    from compressai.ops import compute_padding
    _, unpad = compute_padding(x.size(2), x.size(3), min_div=2 ** 6)
    xh = torch.nn.functional.pad(out["x_hat"], unpad).clamp(0, 1)
    org = (x * 255).clamp(0, 255).round()
    rec = (xh * 255).clamp(0, 255).round()
    mse = (org - rec).pow(2).mean().item()
    npx = x.size(2) * x.size(3)
    return {"bpp": nbytes(data["strings"]) * 8.0 / npx,
            "psnr": 10 * torch.log10(torch.tensor(255.0 ** 2 / mse)).item(),
            "seconds": el}


def summary(r):
    return {k: r[k] for k in ("bpp", "psnr", "mse")}


def per_image_gap(a, b):
    return {"max_abs_d_bpp": max(abs(x - y) for x, y in zip(a["per_image"]["bpp"], b["per_image"]["bpp"])),
            "max_abs_d_psnr": max(abs(x - y) for x, y in zip(a["per_image"]["psnr"], b["per_image"]["psnr"])),
            "n_bpp_identical": sum(x == y for x, y in zip(a["per_image"]["bpp"], b["per_image"]["bpp"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/kodak")
    ap.add_argument("--rate", default="D10-A040")
    ap.add_argument("--bits", type=int, default=8, help="Weight bit-width of the entropy nets.")
    ap.add_argument("--act_bits", type=int, default=8, help="Activation bit-width during calibration.")
    ap.add_argument("--calib", type=int, default=16, help="Images used for compute_encodings.")
    ap.add_argument("--real_coding_images", type=int, default=1,
                    help="Images run through compress()/decompress() on the materialized model.")
    ap.add_argument("--reference_cells", default="results/rdc/cells_env_aimet",
                    help="In-house sweep cells of this env, for the entropy/w<bits>/pc/minmax point.")
    ap.add_argument("--out", default="results/rdc/aimet/gate2_hybrid_entropy.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import aimet_torch
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme

    model = build_anchor_model(ANCHOR, args.device)
    ck = torch.load(os.path.join(DERIV, f"{args.rate}.pth.tar"),
                    map_location=args.device, weights_only=False)
    model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
    model.update(device=torch.device(args.device))
    files, images = load_corpus(args.dataset, 10 ** 6, args.device)
    from compressai.ops import compute_padding
    pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]

    fp32 = evaluate(model, images, pads)
    print(f"fp32           bpp {fp32['bpp']:.6f}  psnr {fp32['psnr']:.4f}", flush=True)

    names = entropy_nets(model)
    dummies = capture_inputs(model, names, images[0])
    originals = {n: model.get_submodule(n) for n in names}
    sims = {n: QuantizationSimModel(originals[n], dummy_input=dummies[n],
                                    quant_scheme=QuantScheme.min_max,
                                    default_param_bw=args.bits, default_output_bw=args.act_bits)
            for n in names}
    for n in names:
        swap(model, n, sims[n].model)

    # all sims calibrated together, over the codec's own forward
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        for s in sims.values():
            stack.enter_context(aimet_torch.nn.compute_encodings(s.model))
        for x in images[:args.calib]:
            model(padded(x), training=False, stanh_level=0)

    sim_wa = evaluate(model, images, pads)
    print(f"sim W{args.bits}A{args.act_bits}      bpp {sim_wa['bpp']:.6f}  psnr {sim_wa['psnr']:.4f}", flush=True)
    for s in sims.values():
        strip_activation_quantizers(s.model)
    sim_w = evaluate(model, images, pads)
    print(f"sim W{args.bits} only    bpp {sim_w['bpp']:.6f}  psnr {sim_w['psnr']:.4f}", flush=True)

    for n in names:
        swap(model, n, originals[n])
    mat_report = []
    for n in names:
        mat_report += [dict(r, param=f"{n}.{r['param']}") for r in materialize(sims[n].model, originals[n])]
    mat = evaluate(model, images, pads)
    print(f"materialized   bpp {mat['bpp']:.6f}  psnr {mat['psnr']:.4f}", flush=True)

    gap = per_image_gap(mat, sim_w)
    grid_ok = all(r["max_distinct_values_per_channel"] <= 2 ** args.bits for r in mat_report)
    print(f"materialized vs weight-only sim: max|dbpp| {gap['max_abs_d_bpp']:.3e}, "
          f"max|dPSNR| {gap['max_abs_d_psnr']:.3e}, {gap['n_bpp_identical']}/{len(images)} bpp identical; "
          f"{len(mat_report)} weights on <= 2^{args.bits} grid: {grid_ok}", flush=True)

    ref = None
    ref_path = os.path.join(args.reference_cells, f"kodak__{args.rate}.json")
    if os.path.exists(ref_path):
        pts = {p["name"]: p for p in json.load(open(ref_path))["points"]}
        key = f"entropy/w{args.bits}/pc/minmax"
        if key in pts:
            ref = {"cell": ref_path, "config": key, **summary(pts[key])}
            print(f"in-house {key}  bpp {ref['bpp']:.6f}  psnr {ref['psnr']:.4f}", flush=True)

    coded = []
    for x, f in list(zip(images, files))[:args.real_coding_images]:
        r = real_coding(model, x)
        i = files.index(f)
        r.update({"file": os.path.basename(f), "likelihood_bpp": mat["per_image"]["bpp"][i],
                  "forward_psnr": mat["per_image"]["psnr"][i]})
        coded.append(r)
        print(f"real coding {r['file']}: bpp {r['bpp']:.5f} (likelihood {r['likelihood_bpp']:.5f}), "
              f"psnr {r['psnr']:.4f} (forward {r['forward_psnr']:.4f}), {r['seconds']:.0f}s", flush=True)

    out = {
        "provenance": {"python": platform.python_version(), "torch": torch.__version__,
                       "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                       "aimet_torch": aimet_torch.__version__,
                       "gpu": torch.cuda.get_device_name(0)},
        "dataset": args.dataset, "files": [os.path.basename(f) for f in files],
        "rate_point": args.rate, "anchor": ANCHOR, "rate_measure": "likelihood_estimate",
        "scope": "entropy (hyper + context Conv/ConvTranspose weights)", "nets": names,
        "quant_scheme": "min_max", "param_bw": args.bits, "calibration_act_bw": args.act_bits,
        "n_calibration_images": args.calib,
        "fp32": fp32, "sim_weights_and_activations": sim_wa, "sim_weights_only": sim_w,
        "materialized": mat,
        "check_materialized_vs_weight_only_sim": gap,
        "check_grid": {"pass": grid_ok, "n_params": len(mat_report), "per_param": mat_report},
        "check_rate_moves": {"d_bpp_vs_fp32": mat["bpp"] - fp32["bpp"],
                             "d_psnr_vs_fp32": mat["psnr"] - fp32["psnr"]},
        "in_house_reference": ref,
        "real_coding": coded,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
