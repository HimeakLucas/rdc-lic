"""RDC point cloud with AIMET weight quantization in place of the in-house quantizer.

Mirrors scripts/rdc/sweep_all_corpora.py - same evaluate(), same MAC profile, same
BOPs accounting, one resumable JSON per (corpus, rate point) - with the configuration
space rebuilt on AIMET's schemes:

  uniform - every scope of the in-house sweep plus hyper and context alone, at
            {8,6,4,3,2} bits, per-channel and per-tensor, under three AIMET schemes
            (min_max, post_training_percentile at 99.9, post_training_tf_enhanced)
  mixed   - every block at its own width in {32,8,6,4}, per-channel min_max only,
            as in the in-house sweep

Weights are symmetric, AIMET's default for weights (the asymmetric min_max grid
reproduces the in-house quantizer, so it would only re-measure that cloud).
Activations stay fp32 (act_bits = 32); the quantized weights are materialized back
into the codec, so nothing here runs inside a sim at evaluation time.

Self-test written into every cell: a configuration that quantizes only g_s cannot
move the rate, so its per-image bpp must equal the cell's own fp32 point exactly.

    export PYTHONPATH=src
    python scripts/rdc/aimet/sweep_aimet.py --probe      # time 4 configurations, project the total
    python scripts/rdc/aimet/sweep_aimet.py              # Kodak, 3 rate points
"""
import argparse
import itertools
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, block_of, build_anchor_model, profile_macs_forward  # noqa: E402
from sweep_all_corpora import CORPORA, RATES, evaluate, load_corpus, provenance  # noqa: E402
from weight_quant import restore_weights, snapshot_weights  # noqa: E402
from aimet_quant import apply_aimet, capture_inputs, nets_by_block  # noqa: E402

BLOCKS = ["g_a", "g_s", "hyper", "context"]
DERIV = "models/original_paper/STanH/derivations"
UNIFORM_SCOPES = {
    "g_s": ["g_s"], "g_a": ["g_a"], "transforms": ["g_a", "g_s"],
    "hyper": ["hyper"], "context": ["context"], "entropy": ["hyper", "context"], "all": BLOCKS,
}
UNIFORM_BITS = [8, 6, 4, 3, 2]
MIXED_BITS = [32, 8, 6, 4]
SCHEMES = {"minmax": "min_max", "percentile": "post_training_percentile",
           "tf_enhanced": "post_training_tf_enhanced"}
PERCENTILE = 99.9


def build_configs():
    """Every configuration as (name, bits-per-block, per_channel, scheme), deduplicated."""
    seen, out = {}, []

    def add(name, bits, pc, scheme):
        key = (tuple(bits[b] for b in BLOCKS), pc, scheme)
        if all(v >= 32 for v in bits.values()):
            key = ("fp32",)
        if key in seen:
            return
        seen[key] = name
        out.append({"name": name, "bits": dict(bits), "per_channel": pc, "scheme": scheme})

    add("fp32", {b: 32 for b in BLOCKS}, True, "minmax")
    for scope, blocks in UNIFORM_SCOPES.items():
        for w in UNIFORM_BITS:
            for pc in (True, False):
                for scheme in SCHEMES:
                    bits = {b: (w if b in blocks else 32) for b in BLOCKS}
                    add(f"{scope}/w{w}/{'pc' if pc else 'pt'}/{scheme}", bits, pc, scheme)
    for combo in itertools.product(MIXED_BITS, repeat=len(BLOCKS)):
        bits = dict(zip(BLOCKS, combo))
        tag = "-".join(f"{b}{bits[b]}" for b in BLOCKS)
        add(f"mix/{tag}/pc/minmax", bits, True, "minmax")
    return out


def quantize(model, cfg, dummies):
    if cfg["name"] == "fp32":
        return {}, {"n_sims": 0, "n_param_quantizers": 0}
    touched, inv = apply_aimet(model, block_of, cfg["bits"], dummies, per_channel=cfg["per_channel"],
                               scheme=SCHEMES[cfg["scheme"]], symmetric=True, percentile=PERCENTILE)
    return touched, {"n_sims": inv["n_sims"], "n_param_quantizers": inv["n_param_quantizers"]}


def is_g_s_only(cfg):
    return cfg["name"] != "fp32" and all((v >= 32) == (b != "g_s") for b, v in cfg["bits"].items())


def setup_rate(model, snap, rate, images, pads, device):
    restore_weights(model, snap)
    ck = torch.load(os.path.join(DERIV, f"{rate}.pth.tar"), map_location=device, weights_only=False)
    model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
    model.update(device=torch.device(device))
    xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
    _enc, dec_macs = profile_macs_forward(model, xp)
    every_net = [n for nets in nets_by_block(model).values() for n in nets]
    dummies = capture_inputs(model, every_net, xp)
    return dec_macs, dummies


def run_cell(model, snap, configs, corpus, rate, files, images, pads, dec_macs, dummies,
             npx_mean, act_bits, out_path):
    tot_dec = sum(dec_macs.values())
    points, t_cell = [], time.time()
    for k, cfg in enumerate(configs):
        restore_weights(model, snap)
        touched, inv = quantize(model, cfg, dummies)
        r = evaluate(model, images, pads)
        wbits = lambda n: touched.get(n, 32)
        r.update({
            "name": cfg["name"], "bits": cfg["bits"], "per_channel": cfg["per_channel"],
            "scheme": SCHEMES[cfg["scheme"]], "symmetric": True,
            "bops_px_dec": sum(m * wbits(n) * act_bits for n, m in dec_macs.items()) / npx_mean,
            "kmac_px_dec": tot_dec / npx_mean / 1e3,
            "avg_wbits_dec": sum(m * wbits(n) for n, m in dec_macs.items()) / tot_dec,
            "n_modules_quantized": len(touched), **inv,
        })
        points.append(r)
        if (k + 1) % 50 == 0:
            el = time.time() - t_cell
            print(f"    {k+1}/{len(configs)}  {el:.0f}s elapsed, "
                  f"~{el/(k+1)*(len(configs)-k-1):.0f}s left", flush=True)
    restore_weights(model, snap)

    base = next(p for p in points if p["name"] == "fp32")["per_image"]["bpp"]
    gs = [p for p, c in zip(points, configs) if is_g_s_only(c)]
    n_ok = sum(p["per_image"]["bpp"] == base for p in gs)
    self_test = {"g_s_only_configs": len(gs), "g_s_only_dbpp_zero_per_image": n_ok}
    print(f"  self-test: g_s-only dbpp = 0 exact on {n_ok} of {len(gs)}", flush=True)
    with open(out_path, "w") as fh:
        json.dump({"corpus": corpus, "dataset_path": CORPORA[corpus], "rate_point": rate,
                   "anchor": ANCHOR, "rate_measure": "likelihood_estimate", "quantizer": "aimet",
                   "weight_symmetric": True, "percentile": PERCENTILE,
                   "act_bits": act_bits, "files": [os.path.basename(f) for f in files],
                   "macs": {"decoder_total": tot_dec, "pixels_mean": npx_mean, "by_module_decoder": dec_macs},
                   "provenance": {**provenance(), "aimet_torch": _aimet_version()},
                   "self_test": self_test, "points": points}, fh, indent=1)
    print(f"  -> {out_path}  ({len(points)} points, {time.time()-t_cell:.0f}s)", flush=True)


def _aimet_version():
    import aimet_torch
    return aimet_torch.__version__


def probe(model, snap, configs, images, pads, device, n_rates):
    """Time representative configurations and project the full sweep."""
    dec_macs, dummies = setup_rate(model, snap, "D10-A040", images, pads, device)
    by_name = {c["name"]: c for c in configs}
    picks = ["g_s/w8/pc/minmax", "entropy/w4/pc/tf_enhanced", "all/w6/pt/percentile", "all/w4/pc/tf_enhanced"]
    t = {}
    for name in picks:
        cfg = by_name[name]
        restore_weights(model, snap)
        t0 = time.time()
        quantize(model, cfg, dummies)
        tq = time.time() - t0
        evaluate(model, images, pads)
        t[name] = (tq, time.time() - t0 - tq)
        print(f"  {name:28s} quantize {tq:6.2f}s  evaluate {t[name][1]:5.2f}s", flush=True)
    restore_weights(model, snap)

    # quantize cost measured per (block, scheme): a configuration costs the sum over
    # its quantized blocks, plus one evaluation
    t_eval = sum(v[1] for v in t.values()) / len(t)
    cost = {}
    for b in BLOCKS:
        for scheme in SCHEMES:
            cfg = {"name": f"{b}/{scheme}", "bits": {x: (4 if x == b else 32) for x in BLOCKS},
                   "per_channel": True, "scheme": scheme}
            restore_weights(model, snap)
            t0 = time.time()
            quantize(model, cfg, dummies)
            cost[(b, scheme)] = time.time() - t0
    restore_weights(model, snap)
    total = sum(sum(cost[(b, c["scheme"])] for b, v in c["bits"].items() if v < 32) + t_eval
                for c in configs) * n_rates
    print("\nquantize cost per block (s):", flush=True)
    for b in BLOCKS:
        print(f"  {b:8s} " + "  ".join(f"{s_} {cost[(b, s_)]:5.2f}" for s_ in SCHEMES), flush=True)
    print(f"\nprojection: {len(configs)} configurations x {n_rates} rate points = "
          f"{total/3600:.2f} h ({total/60:.0f} min); evaluate {t_eval:.2f}s/config", flush=True)
    return t, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="kodak")
    ap.add_argument("--rates", default=",".join(RATES))
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--act_bits", type=int, default=32)
    ap.add_argument("--out_dir", default="results/rdc/cells_aimet")
    ap.add_argument("--probe", action="store_true", help="Time 4 configurations and project the sweep; write nothing.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from compressai.ops import compute_padding
    configs = build_configs()
    corpora = [c for c in args.corpora.split(",") if c]
    rates = [r for r in args.rates.split(",") if r]
    n_uni = sum(not c["name"].startswith(("mix/", "fp32")) for c in configs)
    print(f"{len(configs)} configurations ({n_uni} uniform, {len(configs)-n_uni-1} mixed, fp32) x "
          f"{len(corpora)} corpora x {len(rates)} rate points\n", flush=True)

    model = build_anchor_model(ANCHOR, args.device)
    snap = snapshot_weights(model)
    if args.probe:
        files, images = load_corpus(CORPORA[corpora[0]], args.limit, args.device)
        pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
        probe(model, snap, configs, images, pads, args.device, len(rates) * len(corpora))
        return

    os.makedirs(args.out_dir, exist_ok=True)
    for corpus in corpora:
        files, images = load_corpus(CORPORA[corpus], args.limit, args.device)
        pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
        npx_mean = sum(x.size(2) * x.size(3) for x in images) / len(images)
        print(f"[{corpus}] {len(files)} images, mean {npx_mean/1e3:.0f} kpx", flush=True)
        for rate in rates:
            out_path = os.path.join(args.out_dir, f"{corpus}__{rate}.json")
            if os.path.exists(out_path):
                print(f"  [have] {os.path.basename(out_path)}", flush=True)
                continue
            try:
                dec_macs, dummies = setup_rate(model, snap, rate, images, pads, args.device)
                print(f"  [{corpus} / {rate}]", flush=True)
                run_cell(model, snap, configs, corpus, rate, files, images, pads, dec_macs, dummies,
                         npx_mean, args.act_bits, out_path)
            except Exception:
                print(f"[fail] {corpus}/{rate}:\n{traceback.format_exc()}", flush=True)
                torch.cuda.empty_cache()
    print("\nall cells done", flush=True)


if __name__ == "__main__":
    main()
