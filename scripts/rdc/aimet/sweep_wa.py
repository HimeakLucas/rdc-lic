"""RDC point cloud under weight AND activation quantization.

Every configuration assigns each block of the codec (g_a, g_s, hyper, context) a
(weight bits, activation bits) pair, runs the codec with those blocks inside AIMET
sims (wa_quant.py), and is measured at several rate points, so it is a curve in
rate-distortion-complexity space. Complexity is bit operations per pixel:

    C = sum over conv/linear modules of  MACs x weight_bits x activation_bits  / pixels

with the bit-widths of the block the module belongs to (32 x 32 for an fp32 block).
Decoder-side and encoder-side sums are stored separately.

Families of configurations:
  uniform   - one (W, A) pair for the whole codec, over a W x A grid and every scheme
  one-block - a single block quantized over a W x A grid, the rest fp32: the
              sensitivity of each block on its own
  mixed     - every block picks its own pair from that block's menu, one scheme (the
              full factorial of the menus)

All sims of a configuration are calibrated together over the codec forward, on a
calibration set disjoint from the evaluation corpus, separately at each rate point.

One JSON per (corpus, rate point), written incrementally and resumable: configurations
already in the file are skipped, so families can be added in separate runs.

Self-test written into every cell: a configuration that quantizes only g_s cannot move
the rate (g_s runs after the entropy decoder), so its per-image bpp must equal the
cell's own fp32 point exactly.

    export PYTHONPATH=src
    python scripts/rdc/aimet/sweep_wa.py --probe                 # time a few configurations
    python scripts/rdc/aimet/sweep_wa.py --families uniform
    python scripts/rdc/aimet/sweep_wa.py --families one-block --block_w 10,8,6 --block_a 12,10,8
    python scripts/rdc/aimet/sweep_wa.py --families mixed --menu W10A12,W8A12,W8A8 --menu_hyper W10A12,W8A8
    python scripts/rdc/aimet/sweep_wa.py --families mixed --menu FP32,W8A8,W6A10 --shuffle_seed 1130
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, block_of, build_anchor_model, profile_macs_forward  # noqa: E402
from sweep_all_corpora import CORPORA, evaluate, load_corpus, provenance  # noqa: E402
from aimet_quant import capture_inputs, nets_by_block  # noqa: E402
from wa_quant import SCHEMES, build_sims, calibrate, swapped  # noqa: E402

BLOCKS = ["g_a", "g_s", "hyper", "context"]
DERIV = "models/original_paper/STanH/derivations"
# Five points across the derivations' range. D10 is the anchor's own operating point
# (uniform latent quantizer); the others are STanH derivations below and above it.
RATES = ["D01-A040", "D03-A040", "D10-A040", "D11-A040", "D13-A040"]
UNIFORM_W = [16, 12, 10, 8, 6, 4]
UNIFORM_A = [32, 16, 12, 10, 8, 6]
FP32 = (32, 32)


def pair_tag(wa):
    return "FP32" if tuple(wa) == FP32 else f"W{wa[0]}A{wa[1]}"


def parse_pair(tag):
    if tag == "FP32":
        return FP32
    w, a = tag[1:].split("A")
    return int(w), int(a)


def family_of(spec):
    pairs = [tuple(spec[b]) for b in BLOCKS]
    quantized = [p for p in pairs if p != FP32]
    if not quantized:
        return "fp32"
    if len(set(pairs)) == 1:
        return "uniform"
    return "one-block" if len(quantized) == 1 else "mixed"


def build_configs(families, schemes, menus, mixed_scheme, block_grid=()):
    """Every configuration as {name, family, spec, scheme}, deduplicated on (spec, scheme).

    `menus` maps each block to the pairs it picks from in the mixed family; `block_grid`
    lists the pairs of the one-block family.
    """
    seen, out = set(), []

    def add(spec, scheme):
        fam = family_of(spec)
        key = ("fp32",) if fam == "fp32" else (tuple(tuple(spec[b]) for b in BLOCKS), scheme)
        if key in seen:
            return
        seen.add(key)
        if fam == "fp32":
            name = "fp32"
        elif fam == "uniform":
            name = f"uniform/{pair_tag(spec['g_a'])}/{scheme}"
        else:
            name = "mix/" + ",".join(f"{b}:{pair_tag(spec[b])}" for b in BLOCKS) + f"/{scheme}"
        out.append({"name": name, "family": fam, "spec": {b: list(spec[b]) for b in BLOCKS}, "scheme": scheme})

    add({b: FP32 for b in BLOCKS}, schemes[0])
    if "uniform" in families:
        for scheme in schemes:
            for w in UNIFORM_W:
                for a in UNIFORM_A:
                    add({b: (w, a) for b in BLOCKS}, scheme)
    if "one-block" in families:
        for block in BLOCKS:
            for wa in block_grid:
                add({b: (wa if b == block else FP32) for b in BLOCKS}, mixed_scheme)
    if "mixed" in families:
        for combo in itertools.product(*[menus[b] for b in BLOCKS]):
            add(dict(zip(BLOCKS, combo)), mixed_scheme)
    return out


def bops(macs_by_module, spec):
    """sum MACs x W x A over the modules, each charged its block's bit-widths."""
    total = 0
    for n, m in macs_by_module.items():
        w, a = spec.get(block_of(n), FP32)
        total += m * w * a
    return total


def setup_rate(model, rate, images, pads, calib, device):
    ck = torch.load(os.path.join(DERIV, f"{rate}.pth.tar"), map_location=device, weights_only=False)
    model.upload_stanh_values(ck["state_dict"] if "state_dict" in ck else ck, index=0)
    model.update(device=torch.device(device))
    xp = torch.nn.functional.pad(images[0], pads[0][0], mode="constant", value=0)
    enc_macs, dec_macs = profile_macs_forward(model, xp)
    every_net = [n for nets in nets_by_block(model).values() for n in nets]
    dummies = capture_inputs(model, every_net, calib[0])
    return enc_macs, dec_macs, dummies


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


def is_g_s_only(cfg):
    return cfg["family"] == "one-block" and tuple(cfg["spec"]["g_s"]) != FP32


def write_cell(path, header, points, failed):
    base = next((p for p in points if p["name"] == "fp32"), None)
    gs = [p for p in points if is_g_s_only(p)]
    n_ok = sum(p["per_image"]["bpp"] == base["per_image"]["bpp"] for p in gs) if base else 0
    cell = dict(header, self_test={"g_s_only_configs": len(gs), "g_s_only_dbpp_zero_per_image": n_ok},
                failed=failed, points=points)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(cell, fh, indent=1)
    os.replace(tmp, path)
    return cell["self_test"]


def run_cell(model, configs, corpus, rate, files, images, pads, calib, calib_info, npx_mean,
             percentile, out_path, device):
    enc_macs, dec_macs, dummies = setup_rate(model, rate, images, pads, calib, device)
    tot_enc, tot_dec = sum(enc_macs.values()), sum(dec_macs.values())
    import aimet_torch
    header = {"corpus": corpus, "dataset_path": CORPORA[corpus], "rate_point": rate, "anchor": ANCHOR,
              "rate_measure": "likelihood_estimate", "quantizer": "aimet-sim",
              "quantsim_config": "default (per-channel symmetric weights, asymmetric activations, fp32 biases)",
              "calibration": dict(calib_info, mode="joint, per configuration and rate point"),
              "percentile": percentile, "files": [os.path.basename(f) for f in files],
              "macs": {"decoder_total": tot_dec, "encoder_total": tot_enc, "pixels_mean": npx_mean,
                       "by_module_decoder": dec_macs, "by_module_encoder": enc_macs},
              "provenance": {**provenance(), "aimet_torch": aimet_torch.__version__}}
    points, failed = [], []
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        points = old["points"]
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
                  # BOPs in units of one fp32 MAC (32 x 32 bit operations)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="kodak")
    ap.add_argument("--rates", default=",".join(RATES))
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--families", default="uniform", help="Comma list of: uniform, one-block, mixed.")
    ap.add_argument("--schemes", default="tf_enhanced,minmax,percentile", help="Schemes of the uniform family.")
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
    ap.add_argument("--calib_batch", type=int, default=1, help="Images per calibration forward.")
    ap.add_argument("--out_dir", default="results/rdc/cells_wa")
    ap.add_argument("--probe", action="store_true", help="Time a few configurations at one rate point; write nothing.")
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
        # Same seed, same order in every rate process; an interrupted run then leaves a uniform
        # random sample of the configurations instead of one corner of the grid. fp32 stays first.
        rest = configs[1:]
        random.Random(args.shuffle_seed).shuffle(rest)
        configs = configs[:1] + rest
    corpora = [c for c in args.corpora.split(",") if c]
    rates = [r for r in args.rates.split(",") if r]
    by_family = {}
    for c in configs:
        by_family[c["family"]] = by_family.get(c["family"], 0) + 1
    print(f"{len(configs)} configurations {by_family} x {len(corpora)} corpora x {len(rates)} rate points\n", flush=True)

    model = build_anchor_model(ANCHOR, args.device)
    calib_files, calib_images = load_corpus(args.calib, args.calib_limit, args.device)
    bs = args.calib_batch
    calib = [torch.cat(calib_images[i:i + bs], dim=0) for i in range(0, len(calib_images), bs)]
    calib_info = {"dataset_path": args.calib, "files": [os.path.basename(f) for f in calib_files],
                  "batch_size": bs}

    for corpus in corpora:
        files, images = load_corpus(CORPORA[corpus], args.limit, args.device)
        pads = [compute_padding(x.size(2), x.size(3), min_div=2 ** 6) for x in images]
        npx_mean = sum(x.size(2) * x.size(3) for x in images) / len(images)
        print(f"[{corpus}] {len(files)} images, mean {npx_mean/1e3:.0f} kpx; "
              f"calibration {len(calib_files)} images in {len(calib)} batches", flush=True)
        if args.probe:
            _e, _d, dummies = setup_rate(model, rates[0], images, pads, calib, args.device)
            step = max(1, len(configs) // 8)
            for cfg in configs[::step]:
                t0 = time.time()
                r, _inv = measure(model, cfg, dummies, calib, images, pads, args.percentile)
                print(f"  {cfg['name']:58s} bpp {r['bpp']:.4f} psnr {r['psnr']:6.2f}  {time.time()-t0:5.1f}s", flush=True)
            return
        os.makedirs(args.out_dir, exist_ok=True)
        for rate in rates:
            print(f"  [{corpus} / {rate}]", flush=True)
            run_cell(model, configs, corpus, rate, files, images, pads, calib, calib_info, npx_mean,
                     args.percentile, os.path.join(args.out_dir, f"{corpus}__{rate}.json"), args.device)
    print("\nall cells done", flush=True)


if __name__ == "__main__":
    main()
