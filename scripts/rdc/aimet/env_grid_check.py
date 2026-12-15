"""Which part of the in-house quantizer depends on the software environment.

    # in each env (py3.8 or 3.10; no AIMET needed):
    python scripts/rdc/aimet/env_grid_check.py dump --out results/rdc/aimet/grids_<env>.json
    # then, in either env:
    python scripts/rdc/aimet/env_grid_check.py compare \
        results/rdc/aimet/grids_stanh.json results/rdc/aimet/grids_aimet.json

`dump` hashes every quantized weight of the uniform `all` scope (8/4/2 bits,
per-channel/per-tensor, minmax/percentile). The weights come from the frozen anchor,
so the grids do not depend on the rate point. `compare` reports, per configuration,
how many weights differ between the two dumps, and adds the cloud shift between the
old and new Kodak cells (quantiles, and restricted to configurations within 2x the
fp32 MSE).
"""
import argparse
import hashlib
import json
import os
import platform
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import ANCHOR, block_of, build_anchor_model  # noqa: E402
from weight_quant import QUANTIZABLE, apply_mixed, restore_weights, snapshot_weights  # noqa: E402

BITS = (8, 4, 2)
RATES = ("D01-A040", "D10-A040", "D13-A040")


def dump(args):
    model = build_anchor_model(ANCHOR, args.device)
    snap = snapshot_weights(model)
    grids = {}
    for w in BITS:
        for pc in (True, False):
            for mode in ("minmax", "percentile"):
                restore_weights(model, snap)
                apply_mixed(model, block_of, {b: w for b in ("g_a", "g_s", "hyper", "context")},
                            per_channel=pc, mode=mode)
                grids[f"all/w{w}/{'pc' if pc else 'pt'}/{mode}"] = {
                    n: hashlib.sha256(m.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)}
    restore_weights(model, snap)
    prov = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"provenance": prov, "grids": grids}, fh, indent=1)
    print(f"-> {args.out}")


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def compare(args):
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    per_cfg = {}
    for cfg, ha in a["grids"].items():
        hb = b["grids"][cfg]
        per_cfg[cfg] = {"n_weights": len(ha), "n_differ": sum(ha[n] != hb[n] for n in ha)}
        print(f"{cfg:24s} {per_cfg[cfg]['n_differ']:4d} of {len(ha)} weights differ")
    by_mode = {m: {"n_configs": sum(1 for c in per_cfg if c.endswith(m)),
                   "n_configs_bit_identical": sum(1 for c, v in per_cfg.items() if c.endswith(m) and v["n_differ"] == 0)}
               for m in ("minmax", "percentile")}

    rel_bpp, rel_bpp_ok, rel_mse_ok = [], [], []
    for r in RATES:
        old = {p["name"]: p for p in json.load(open(os.path.join(args.old_cells, f"kodak__{r}.json")))["points"]}
        new = {p["name"]: p for p in json.load(open(os.path.join(args.new_cells, f"kodak__{r}.json")))["points"]}
        mse_cap = 2 * new["fp32"]["mse"]
        for k, p in new.items():
            d_bpp = abs(p["bpp"] - old[k]["bpp"]) / old[k]["bpp"]
            rel_bpp.append(d_bpp)
            if p["mse"] <= mse_cap and old[k]["mse"] <= 2 * old["fp32"]["mse"]:
                rel_bpp_ok.append(d_bpp)
                rel_mse_ok.append(abs(p["mse"] - old[k]["mse"]) / old[k]["mse"])
    shift = {"n_points": len(rel_bpp), "median_rel_d_bpp": quantile(rel_bpp, 0.5),
             "p99_rel_d_bpp": quantile(rel_bpp, 0.99), "max_rel_d_bpp": max(rel_bpp),
             "within_2x_fp32_mse": {"n_points": len(rel_bpp_ok), "max_rel_d_bpp": max(rel_bpp_ok),
                                    "max_rel_d_mse": max(rel_mse_ok)}}
    print(json.dumps({"by_mode": by_mode, "cloud_shift": shift}, indent=1))
    with open(args.out, "w") as fh:
        json.dump({"envs": [a["provenance"], b["provenance"]], "by_mode": by_mode,
                   "per_config": per_cfg, "cloud_shift": shift,
                   "cells": [args.old_cells, args.new_cells]}, fh, indent=1)
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="hash the quantized weight grids in this env")
    d.add_argument("--out", required=True)
    d.add_argument("--device", default="cuda")
    c = sub.add_parser("compare", help="diff two dumps and summarise the cloud shift")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--old_cells", default="results/rdc/cells")
    c.add_argument("--new_cells", default="results/rdc/cells_env_aimet")
    c.add_argument("--out", default="results/rdc/aimet/env_grid_check.json")
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else compare(args)


if __name__ == "__main__":
    main()
