"""Per-block menus for the mixed family, read off the one-block sweep.

The one-block family quantizes a single block over a W x A grid with the rest of the
codec in fp32, so it measures what each (W, A) pair costs that block alone: rate,
distortion, and the block's share of the bit operations (proportional to W x A).

A pair is kept in the block's menu if no other pair of the same block is at least as
cheap and at least as good in both rate and distortion (means over the rate points,
relative to fp32). Pairs that only differ by less than --tol are treated as tied, and
the cheaper one wins the tie. The mixed family is the full factorial of these menus.

    python scripts/rdc/aimet/block_menus.py --cells "results/rdc/cells_wa/kodak__*.json"
"""
import argparse
import glob
import json
import os

import numpy as np

BLOCKS = ["g_a", "g_s", "hyper", "context"]
FP32 = (32, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/rdc/cells_wa/kodak__*.json")
    ap.add_argument("--scheme", default="tf_enhanced")
    ap.add_argument("--tol", type=float, default=0.001, help="Relative difference treated as a tie.")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0,
                    help="Drop pairs that push the block past this MSE ratio at any rate point.")
    ap.add_argument("--out", default="results/rdc/aimet/wa_block_menus.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.cells))
    tables = [{p["name"]: p for p in json.load(open(f))["points"]} for f in files]
    names = set.intersection(*[set(t) for t in tables])
    fp_bpp = np.array([t["fp32"]["bpp"] for t in tables])
    fp_mse = np.array([t["fp32"]["mse"] for t in tables])

    out = {"cells": args.cells, "n_rate_points": len(files), "scheme": args.scheme, "tol": args.tol,
           "max_mse_ratio": args.max_mse_ratio, "blocks": {}}
    for block in BLOCKS:
        rows = []
        for n in sorted(names):
            p = tables[0][n]
            if p["family"] != "one-block" or p["scheme"] != args.scheme or tuple(p["spec"][block]) == FP32:
                continue
            w, a = p["spec"][block]
            r = np.array([t[n]["bpp"] for t in tables]) / fp_bpp
            d = np.array([t[n]["mse"] for t in tables]) / fp_mse
            rows.append({"pair": f"W{w}A{a}", "wa": w * a, "rate_ratio": float(r.mean()), "mse_ratio": float(d.mean()),
                         "max_mse_ratio": float(d.max()), "max_rate_ratio": float(r.max())})
        rows.sort(key=lambda x: (x["wa"], x["rate_ratio"] + x["mse_ratio"]))
        t = 1.0 + args.tol
        for x in rows:
            x["admissible"] = bool(x["max_mse_ratio"] <= args.max_mse_ratio)
            # dominated by a pair that is no more expensive and no worse on both axes (ties go to the cheaper)
            x["dominated_by"] = next((y["pair"] for y in rows if y is not x and y["wa"] <= x["wa"]
                                      and y["rate_ratio"] <= x["rate_ratio"] * t and y["mse_ratio"] <= x["mse_ratio"] * t
                                      and (y["wa"] < x["wa"] or y["rate_ratio"] + y["mse_ratio"] < x["rate_ratio"] + x["mse_ratio"])),
                                     None)
        menu = [x["pair"] for x in rows if x["admissible"] and x["dominated_by"] is None]
        out["blocks"][block] = {"menu": menu, "pairs": rows}
        print(f"\n{block}: menu = {','.join(menu)}")
        print(f"  {'pair':8s} {'WxA':>4s} {'rate':>8s} {'mse':>8s} {'max mse':>8s}  note")
        for x in rows:
            note = "" if x["admissible"] and x["dominated_by"] is None else (
                "not admissible" if not x["admissible"] else f"dominated by {x['dominated_by']}")
            print(f"  {x['pair']:8s} {x['wa']:4d} {100*(x['rate_ratio']-1):+7.2f}% {100*(x['mse_ratio']-1):+7.2f}% "
                  f"{100*(x['max_mse_ratio']-1):+7.2f}%  {note}")
    n = 1
    for b in BLOCKS[1:]:
        n *= len(out["blocks"][b]["menu"])
    print(f"\nfull factorial over g_s, hyper, context: {n} configurations")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
