"""RDC point cloud of Cheng2020-attn under weight and activation quantization.

Same families, AIMET placement, calibration, cell format and self-test as sweep_wa.py, on the six
quality levels of cheng2020.py. Calibration runs the parallel pass and measurement the decoder's
serial order. The encoder MAC count covers everything compress() runs.

    export PYTHONPATH=src
    python scripts/rdc/aimet/sweep_wa_cheng.py --probe --rates q3
    bash scripts/rdc/aimet/run_wa_cheng.sh
"""
import argparse
import contextlib
import json
import os
import random
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import cheng2020 as ch  # noqa: E402
from aimet_quant import capture_inputs  # noqa: E402
from sweep_all_corpora import CORPORA, evaluate, load_corpus, provenance  # noqa: E402
from sweep_wa import BLOCKS, FP32, build_configs, parse_pair, write_cell  # noqa: E402
from wa_quant import SCHEMES, build_sims, swapped  # noqa: E402

RATES = [f"q{q}" for q in ch.QUALITIES]


def bops(macs_by_module, spec):
    total = 0
    for n, m in macs_by_module.items():
        w, a = spec.get(ch.block_of(n), FP32)
        total += m * w * a
    return total


def calibrate(model, sims, batches):
    """Encodings of all sims together, over the parallel pass of the codec."""
    import aimet_torch
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        stack.enter_context(ch.order(model, "parallel"))
        for sim in sims.values():
            stack.enter_context(aimet_torch.nn.compute_encodings(sim.model))
        for x in batches:
            model(x)


def setup_rate(rate, images, pads, calib, device):
    model = ch.load(int(rate[1:]), device)
    xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
    enc_macs, dec_macs = ch.profile_macs(model, xp)
    every_net = [n for nets in model.nets_by_block().values() for n in nets]
    with ch.order(model, "parallel"):
        dummies = capture_inputs(model, every_net, calib[0])
    return model, enc_macs, dec_macs, dummies


def measure(model, cfg, dummies, calib, images, pads, percentile):
    spec = {b: tuple(cfg["spec"][b]) for b in BLOCKS}
    if cfg["family"] == "fp32":
        return evaluate(model, images, pads), {"n_sims": 0, "n_param_quantizers": 0, "n_act_quantizers": 0}
    sims, inv = build_sims(model, spec, dummies, scheme=cfg["scheme"], percentile=percentile)
    with swapped(model, sims):
        calibrate(model, sims, calib)
        r = evaluate(model, images, pads)
    del sims
    return r, inv


def run_cell(configs, corpus, rate, files, images, pads, calib, calib_info, npx_mean, percentile, out_path, device):
    model, enc_macs, dec_macs, dummies = setup_rate(rate, images, pads, calib, device)
    tot_enc, tot_dec = sum(enc_macs.values()), sum(dec_macs.values())
    import aimet_torch
    import compressai
    header = {"corpus": corpus, "dataset_path": CORPORA[corpus], "rate_point": rate,
              "codec": "cheng2020-attn", "anchor": f"compressai {compressai.__version__} zoo, cheng2020-attn, "
                                                   f"metric mse, quality {rate[1:]}",
              "rate_measure": "likelihood_estimate, serial decoding order", "quantizer": "aimet-sim",
              "quantsim_config": "default (per-channel symmetric weights, asymmetric activations, fp32 biases)",
              "calibration": dict(calib_info, mode="joint, per configuration and rate point, parallel pass"),
              "percentile": percentile, "files": [os.path.basename(f) for f in files],
              "macs": {"decoder_total": tot_dec, "encoder_total": tot_enc, "pixels_mean": npx_mean,
                       "by_module_decoder": dec_macs, "by_module_encoder": enc_macs,
                       "encoder_definition": "every net compress() runs: " + ", ".join(ch.ENCODER_NETS),
                       "decoder_definition": "every net decompress() runs: " + ", ".join(ch.DECODER_NETS)},
              "provenance": {**provenance(), "aimet_torch": aimet_torch.__version__,
                             "compressai": compressai.__version__}}
    points, failed = [], []
    if os.path.exists(out_path):
        points = json.load(open(out_path))["points"]
        print(f"  [resume] {len(points)} points already in {os.path.basename(out_path)}", flush=True)
    have = {p["name"] for p in points}
    todo = [c for c in configs if c["name"] not in have]
    t_cell = time.time()
    for k, cfg in enumerate(todo):
        try:
            t0 = time.time()
            r, inv = measure(model, cfg, dummies, calib, images, pads, percentile)
        except Exception:
            failed.append({"name": cfg["name"], "error": traceback.format_exc(limit=3)})
            print(f"[fail] {cfg['name']}:\n{traceback.format_exc()}", flush=True)
            torch.cuda.empty_cache()
            continue
        spec = {b: tuple(cfg["spec"][b]) for b in BLOCKS}
        b_dec, b_enc = bops(dec_macs, spec), bops(enc_macs, spec)
        r.update({"name": cfg["name"], "family": cfg["family"], "spec": cfg["spec"],
                  "scheme": cfg["scheme"] if cfg["family"] != "fp32" else None,
                  "bops_px_dec": b_dec / npx_mean, "bops_px_enc": b_enc / npx_mean,
                  "kmac_px_dec": tot_dec / npx_mean / 1e3, "kmac_px_enc": tot_enc / npx_mean / 1e3,
                  "kmaceq_px_dec": b_dec / npx_mean / 1024 / 1e3,
                  "kmaceq_px_enc": b_enc / npx_mean / 1024 / 1e3, **inv})
        points.append(r)
        print(f"    {k+1}/{len(todo)} {cfg['name']:58s} bpp {r['bpp']:.4f} psnr {r['psnr']:6.2f} "
              f"C {r['kmaceq_px_dec']:6.1f}  {time.time()-t0:4.1f}s", flush=True)
        if (k + 1) % 10 == 0:
            write_cell(out_path, header, points, failed)
            el = time.time() - t_cell
            print(f"    -- {el:.0f}s elapsed, ~{el/(k+1)*(len(todo)-k-1):.0f}s left in this cell", flush=True)
    st = write_cell(out_path, header, points, failed)
    print(f"  self-test: g_s-only dbpp = 0 exact on {st['g_s_only_dbpp_zero_per_image']} of {st['g_s_only_configs']}",
          flush=True)
    print(f"  -> {out_path}  ({len(points)} points, {len(failed)} failed, {time.time()-t_cell:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="kodak")
    ap.add_argument("--rates", default=",".join(RATES), help="Quality levels, q1 to q6.")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--families", default="uniform", help="Comma list of: uniform, one-block, mixed.")
    ap.add_argument("--schemes", default="tf_enhanced", help="Schemes of the uniform family.")
    ap.add_argument("--block_w", default="10,8,6", help="Weight bits of the one-block grid.")
    ap.add_argument("--block_a", default="12,10,8", help="Activation bits of the one-block grid.")
    ap.add_argument("--menu", default="FP32,W16A16,W8A12,W8A8",
                    help="(W, A) pairs a decoder-side block (g_s, hyper, context) picks from, mixed family.")
    for b in BLOCKS[1:]:
        ap.add_argument(f"--menu_{b}", default=None, help=f"Menu of {b}; defaults to --menu.")
    ap.add_argument("--menu_g_a", default="FP32", help="Menu of the encoder transform, mixed family.")
    ap.add_argument("--mixed_scheme", default="tf_enhanced", help="Scheme of the one-block and mixed families.")
    ap.add_argument("--percentile", type=float, default=99.99)
    ap.add_argument("--shuffle_seed", type=int, default=-1,
                    help="Measure the configurations in a random order fixed by this seed (-1: grid order).")
    ap.add_argument("--calib", default="datasets/calib_div2k", help="Calibration images, disjoint from the corpus.")
    ap.add_argument("--calib_limit", type=int, default=16)
    ap.add_argument("--out_dir", default="results/rdc/cells_wa_cheng2020")
    ap.add_argument("--probe", action="store_true", help="Time a few configurations at the first rate; write nothing.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from compressai.ops import compute_padding
    families = [f for f in args.families.split(",") if f]
    schemes = [s for s in args.schemes.split(",") if s]
    for s in schemes + [args.mixed_scheme]:
        if s not in SCHEMES:
            raise SystemExit(f"unknown scheme {s}")
    menus = {b: [parse_pair(t) for t in (getattr(args, f"menu_{b}") or args.menu).split(",")] for b in BLOCKS}
    block_grid = [(int(w), int(a)) for w in args.block_w.split(",") for a in args.block_a.split(",")]
    configs = build_configs(families, schemes, menus, args.mixed_scheme, block_grid)
    if args.shuffle_seed >= 0:
        rest = configs[1:]
        random.Random(args.shuffle_seed).shuffle(rest)
        configs = configs[:1] + rest
    rates = [r for r in args.rates.split(",") if r]
    bad = [r for r in rates if r not in RATES]
    if bad:
        raise SystemExit(f"unknown rate points {bad}; use {RATES}")
    by_family = {}
    for c in configs:
        by_family[c["family"]] = by_family.get(c["family"], 0) + 1
    print(f"{len(configs)} configurations {by_family} x {len(rates)} rate points\n", flush=True)

    calib_files, calib_images = load_corpus(args.calib, args.calib_limit, args.device)
    calib_info = {"dataset_path": args.calib, "files": [os.path.basename(f) for f in calib_files], "batch_size": 1}
    for corpus in [c for c in args.corpora.split(",") if c]:
        files, images = load_corpus(CORPORA[corpus], args.limit, args.device)
        pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
        npx_mean = sum(x.size(2) * x.size(3) for x in images) / len(images)
        print(f"[{corpus}] {len(files)} images, mean {npx_mean/1e3:.0f} kpx; calibration {len(calib_files)} images",
              flush=True)
        if args.probe:
            model, enc, dec, dummies = setup_rate(rates[0], images, pads, calib_images, args.device)
            print(f"  {rates[0]}: decoder {sum(dec.values())/npx_mean/1e3:.1f} kMAC/px, "
                  f"encoder {sum(enc.values())/npx_mean/1e3:.1f} kMAC/px", flush=True)
            step = max(1, len(configs) // 8)
            for cfg in configs[::step]:
                t0 = time.time()
                r, _inv = measure(model, cfg, dummies, calib_images, images, pads, args.percentile)
                print(f"  {cfg['name']:58s} bpp {r['bpp']:.4f} psnr {r['psnr']:6.2f}  {time.time()-t0:5.1f}s", flush=True)
            return
        os.makedirs(args.out_dir, exist_ok=True)
        for rate in rates:
            print(f"  [{corpus} / {rate}]", flush=True)
            run_cell(configs, corpus, rate, files, images, pads, calib_images, calib_info, npx_mean,
                     args.percentile, os.path.join(args.out_dir, f"{corpus}__{rate}.json"), args.device)
    print("\nall cells done", flush=True)


if __name__ == "__main__":
    main()
