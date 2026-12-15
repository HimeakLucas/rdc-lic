"""How the curve cost (ICIP 2026, Eq. 9) can reward a worse top rate point.

The curve cost weights each rate point by the projected length of its segments. A top point that
degrades until it lands near the one below shortens the last segment and takes weight from the
point farthest from the plane, so the cost falls. For each codec: the winners of the curve, point
and mean costs at the streaming application with their per-level weights, a counterfactual with a
better top-level MSE, and, over the plane, what the curve winner costs under the other two costs.

    python scripts/rdc/curve_cost_check.py
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import STREAMING, pointwise_dominated, spec_label  # noqa: E402
from codec_cost import curve_cost_row  # noqa: E402
from compare_codecs import in_set, merged, subset  # noqa: E402
from selector_check import costs  # noqa: E402

CODECS = {"wacnn": "results/rdc/cells_wa/kodak__*.json,results/rdc/cells_wa_factorial/kodak__*.json",
          "cheng2020": "results/rdc/cells_wa_cheng2020/kodak__*.json"}


def weights(D, R, C, l, g):
    """Weight of each rate point in the curve cost: half the projected length of its two segments."""
    s = D + l * R + g * C
    q = s / (1 + l * l + g * g)
    ell = np.sqrt(np.diff(D - q) ** 2 + np.diff(R - q * l) ** 2 + np.diff(C - q * g) ** 2)
    w = np.zeros(len(D))
    w[:-1] += ell / 2
    w[1:] += ell / 2
    return w / w.sum(), ell


def streaming(d, idx, fp, max_mse_ratio):
    D, R, C = d["D"], d["R"], d["C"]
    l, g = STREAMING
    gam = np.array([g])
    norm = np.sqrt(1 + l * l + g * g)
    z = (D + l * R + g * C) / norm
    J = {"curve": curve_cost_row(D, R, C, l, gam)[0], "point": z.min(axis=0), "mean": z.mean(axis=0)}
    win = {c: int(idx[np.argmin(J[c][idx])]) for c in J}
    lab = [spec_label(m["spec"]) for m in d["meta"]]
    out = {"winners": {}, "ranks": {}}
    for c, i in win.items():
        w, ell = weights(D[:, i], R[:, i], C[:, i], l, g)
        out["winners"][c] = {
            "label": lab[i], "costs": {k: float(J[k][i]) for k in J},
            "per_level": [{"rate_point": r, "bpp": float(R[k, i] / 62.208), "mse": float(D[k, i]),
                           "mse_ratio_to_fp32": float(D[k, i] / D[k, fp]), "distance": float(z[k, i]),
                           "curve_weight": float(w[k])} for k, r in enumerate(d["rates"])],
            "segment_lengths": ell.tolist()}
        out["ranks"][c] = {k: {"rank": int((J[k][idx] < J[k][i]).sum()) + 1,
                               "extra_pct": float(100 * (J[k][i] / J[k][idx].min() - 1))} for k in J}
    out["curve_winner_pointwise_dominated"] = win["curve"] in pointwise_dominated(D, R, C, idx)
    # counterfactual: a better top level for the curve winner, nothing else changes
    i, top = win["curve"], len(D) - 1
    cf = []
    for name, j in (("point winner", win["point"]), ("FP32", fp)):
        Dx = D[:, [i]].copy()
        Dx[top, 0] = D[top, j]
        jc = float(curve_cost_row(Dx, R[:, [i]], C[:, [i]], l, gam)[0, 0])
        cf.append({"top_level_mse_from": name, "mse_before": float(D[top, i]), "mse_after": float(D[top, j]),
                   "curve_cost_before": float(J["curve"][i]), "curve_cost_after": jc,
                   "rank_after": int((J["curve"][idx] < jc).sum()) + 1})
    out["counterfactual_top_level"] = cf
    out["n_admissible"] = int(len(idx))
    return out


def plane(d, adm, fp, step_db):
    D, R, C = d["D"][:, adm], d["R"][:, adm], d["C"][:, adm]
    db = np.arange(-60, 40 + 1e-9, step_db)
    lam = gam = 10 ** (db / 10)
    J = {c: costs(D, R, C, lam, gam, c) for c in ("curve", "point", "mean")}
    wc, wm = J["curve"].argmin(-1), J["mean"].argmin(-1)
    out = {}
    for other in ("mean", "point"):
        x = 100 * (np.take_along_axis(J[other], wc[..., None], -1)[..., 0] / J[other].min(-1) - 1)
        out[f"curve_winner_under_{other}"] = {"share_over_1pct": float((x > 1).mean()),
                                              "share_over_5pct": float((x > 5).mean()), "max_pct": float(x.max())}
    worst = (D / d["D"][:, [fp]]).max(axis=0)
    out["worst_level_mse_ratio_of_winner"] = {
        "curve_median": float(np.median(worst[wc])), "mean_median": float(np.median(worst[wm])),
        "curve_share_over_1.75": float((worst[wc] > 1.75).mean()), "mean_share_over_1.75": float((worst[wm] > 1.75).mean())}
    out["grid_step_db"] = step_db
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_mse_ratio", type=float, default=2.0)
    ap.add_argument("--step_db", type=float, default=1.0)
    ap.add_argument("--out", default="results/rdc/aimet/curve_cost_check.json")
    args = ap.parse_args()

    report = {"max_mse_ratio": args.max_mse_ratio, "streaming": {"lambda": STREAMING[0], "gamma": STREAMING[1]}}
    for codec, pats in CODECS.items():
        d = merged(pats.split(","))
        d = subset(d, np.array([in_set(m, True) for m in d["meta"]]))
        fp = d["names"].index("fp32")
        adm = (d["D"] <= args.max_mse_ratio * d["D"][:, [fp]]).all(axis=0)
        s = streaming(d, np.nonzero(adm)[0], fp, args.max_mse_ratio)
        p = plane(d, adm, fp, args.step_db)
        report[codec] = {"cells": pats, "streaming": s, "plane": p}
        print(f"\n{codec}: {s['n_admissible']} admissible")
        for c, w in s["winners"].items():
            r = s["ranks"][c]
            print(f"  {c:5s} winner {w['label']:24s} ranks: curve {r['curve']['rank']}, point {r['point']['rank']} "
                  f"({r['point']['extra_pct']:+.2f}%), mean {r['mean']['rank']} ({r['mean']['extra_pct']:+.2f}%); "
                  f"top level MSE x{w['per_level'][-1]['mse_ratio_to_fp32']:.2f} FP32, weight {w['per_level'][-1]['curve_weight']:.3f}")
        for cf in s["counterfactual_top_level"]:
            print(f"  counterfactual: top-level MSE {cf['mse_before']:.2f} -> {cf['mse_after']:.2f} ({cf['top_level_mse_from']}): "
                  f"curve cost {cf['curve_cost_before']:.3f} -> {cf['curve_cost_after']:.3f}, rank 1 -> {cf['rank_after']}")
        for k, v in p.items():
            print(f"  {k}: {v}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
