"""Checks on the full decoder factorial against the main weight + activation sweep.

The factorial (aimet/run_wa_factorial.sh) measures every assignment of fp32 or one of the nine
one-block pairs to g_s, hyper and context, with g_a in fp32: 1000 configurations per rate point.
Against the main sweep it answers four questions:

  replication    configurations measured in both sweeps: how far apart, image by image
  additivity     every configuration with two or more quantized blocks, predicted as fp32 plus
                 the sum of what each of its blocks costs alone (the one-block family of the main
                 sweep), in rate and in MSE, relative to fp32 and per rate point
  predicted map  the winners map built from those predictions against the map built from the
                 measurements, over the same candidates; following the prediction is priced with
                 the measured values. Done on the main sweep's configurations and on the factorial
  pruning        the main sweep's map against the same map with the factorial's configurations
                 added: where a configuration outside the mixed menus wins and what it saves

Every number printed is also written to one JSON.

    python scripts/rdc/factorial_check.py
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import BLOCKS, STREAMING, cost_row, load, spec_label  # noqa: E402

FP32 = (32, 32)
COSTS = ("curve", "point")


def spec_of(meta):
    return tuple(tuple(meta["spec"][b]) for b in BLOCKS)


def stats(x):
    x = np.asarray(x, dtype=float).ravel()
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def one_block_columns(data):
    """(block index, pair) -> column of that one-block configuration (tf_enhanced)."""
    out = {}
    for i, m in enumerate(data["meta"]):
        if m["family"] == "one-block" and m["scheme"] == "tf_enhanced":
            s = spec_of(m)
            b = next(k for k in range(len(BLOCKS)) if s[k] != FP32)
            out[(b, s[b])] = i
    return out


def predict(data, ref, one):
    """R and D with every multi-block configuration replaced by the sum of its blocks.

    The relative change of each block alone is read off `ref` (the main sweep) and applied to
    the fp32 point of `data`. Uniform configurations and pairs with no one-block measurement
    keep their measured values. Returns (R, D, columns that were predicted).
    """
    R, D = data["R"].copy(), data["D"].copy()
    f, rf = data["names"].index("fp32"), ref["names"].index("fp32")
    multi = []
    for i, m in enumerate(data["meta"]):
        s = spec_of(m)
        parts = [(b, s[b]) for b in range(len(BLOCKS)) if s[b] != FP32]
        if m["family"] == "uniform" or len(parts) < 2 or not all(p in one for p in parts):
            continue
        multi.append(i)
        R[:, i] = data["R"][:, f] * (1 + sum(ref["R"][:, one[p]] / ref["R"][:, rf] - 1 for p in parts))
        D[:, i] = data["D"][:, f] * (1 + sum(ref["D"][:, one[p]] / ref["D"][:, rf] - 1 for p in parts))
    return R, D, multi


def winners(D, R, C, idx, lam, gam, cost):
    W = np.empty((len(lam), len(gam)), dtype=int)
    for a, l in enumerate(lam):
        W[a] = idx[np.argmin(cost_row(D[:, idx], R[:, idx], C[:, idx], l, gam, cost)[0], axis=1)]
    return W


def priced(W, D, R, C, idx, lam, gam, cost):
    """Measured cost, at each application, of the configuration W picks there."""
    pos = {j: k for k, j in enumerate(idx)}
    rows, out = np.arange(len(gam)), np.empty(W.shape)
    for a, l in enumerate(lam):
        J = cost_row(D[:, idx], R[:, idx], C[:, idx], l, gam, cost)[0]
        out[a] = J[rows, [pos[j] for j in W[a]]]
    return out


def map_check(data, Rp, Dp, ratio, lam, gam, star):
    """Predicted against measured map over the same candidates, for both costs."""
    D, R, C, meta = data["D"], data["R"], data["C"], data["meta"]
    f = data["names"].index("fp32")
    spec_id = {s: k for k, s in enumerate(sorted({spec_of(m) for m in meta}))}
    sid = np.array([spec_id[spec_of(m)] for m in meta])
    adm_true = (D <= ratio * D[:, [f]]).all(axis=0)
    adm_pred = (Dp <= ratio * D[:, [f]]).all(axis=0)
    it, ip = np.nonzero(adm_true)[0], np.nonzero(adm_pred)[0]
    both = np.union1d(it, ip)
    out = {"n_candidates": len(data["names"]), "n_admissible_measured": int(adm_true.sum()),
           "n_admissible_predicted": int(adm_pred.sum())}
    for cost in COSTS:
        Wt, Wp = winners(D, R, C, it, lam, gam, cost), winners(Dp, Rp, C, ip, lam, gam, cost)
        extra = 100 * (priced(Wp, D, R, C, both, lam, gam, cost) / priced(Wt, D, R, C, both, lam, gam, cost) - 1)
        out[cost] = {"same_winner_share": float((sid[Wt] == sid[Wp]).mean()),
                     "extra_cost_pct": stats(extra),
                     "predicted_winner_inadmissible_share": float((~adm_true[Wp]).mean()),
                     "streaming_measured": spec_label(meta[Wt[star]]["spec"]),
                     "streaming_predicted": spec_label(meta[Wp[star]]["spec"]),
                     "n_winners_measured": int(len(np.unique(sid[Wt])))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/rdc/cells_wa/kodak__*.json", help="Cells of the main sweep.")
    ap.add_argument("--factorial", default="results/rdc/cells_wa_factorial/kodak__*.json",
                    help="Cells of the decoder factorial.")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0, help="Admissibility filter of the maps.")
    ap.add_argument("--grid", type=int, default=400, help="Applications per axis, -60 to 40 dB.")
    ap.add_argument("--out", default="results/rdc/aimet/factorial_check.json")
    args = ap.parse_args()

    main_d = load(args.main, "dec")
    fact = load(args.factorial, "dec")
    if main_d["rates"] != fact["rates"]:
        raise SystemExit(f"rate points differ: {main_d['rates']} vs {fact['rates']}")
    lam_db = np.linspace(-60, 40, args.grid)
    lam = gam = 10 ** (lam_db / 10)
    star = (int(np.argmin(abs(lam - STREAMING[0]))), int(np.argmin(abs(gam - STREAMING[1]))))
    report = {"main_cells": args.main, "factorial_cells": args.factorial, "rate_points": fact["rates"],
              "n_factorial_configurations": len(fact["names"]), "max_mse_ratio": args.max_mse_ratio,
              "grid": args.grid, "units": "errors in percentage points of the change relative to fp32; "
                                          "extra and saved costs in percent of the cost J"}
    print(f"{len(fact['names'])} factorial configurations at {fact['rates']}")

    # 1. replication
    def per_image(files):
        return [{p["name"]: p["per_image"] for p in json.load(open(f))["points"]} for f in files]
    mt, ft = per_image(main_d["files"]), per_image(fact["files"])
    shared = sorted(set(main_d["names"]) & set(fact["names"]))
    diffs, worst, identical = [], (0.0, ""), 0
    for n in shared:
        same = True
        for r, (a, b) in enumerate(zip(mt, ft)):
            for key in ("bpp", "mse"):
                x, y = np.array(a[n][key]), np.array(b[n][key])
                d = np.abs(x - y) / np.abs(x)
                diffs.extend(d.tolist())
                same &= bool(np.array_equal(x, y))
                if d.max() > worst[0]:
                    worst = (float(d.max()), f"{n} at {fact['rates'][r]}, {key}")
        identical += same
    diffs = np.array(diffs)
    report["replication"] = {"n_shared": len(shared), "n_bit_identical": identical,
                             "per_image_relative_difference": stats(diffs),
                             "n_values_above_1e-5": int((diffs > 1e-5).sum()), "n_values": len(diffs),
                             "worst": worst[1]}
    print(f"\n[replication] {len(shared)} shared configurations, {identical} bit-identical; per-image relative "
          f"difference median {np.median(diffs):.1e}, max {diffs.max():.1e} ({worst[1]})")

    # 2. additivity
    one = one_block_columns(main_d)
    in_main = set(main_d["names"])
    f = fact["names"].index("fp32")
    Rp, Dp, multi = predict(fact, main_d, one)
    obs_r = 100 * (fact["R"][:, multi] / fact["R"][:, [f]] - 1).T
    obs_d = 100 * (fact["D"][:, multi] / fact["D"][:, [f]] - 1).T
    pred_r = 100 * (Rp[:, multi] / fact["R"][:, [f]] - 1).T
    pred_d = 100 * (Dp[:, multi] / fact["D"][:, [f]] - 1).T
    err_r, err_d = np.abs(obs_r - pred_r), np.abs(obs_d - pred_d)
    specs = [spec_of(fact["meta"][i]) for i in multi]
    low_a = np.array([min(p[1] for p in s if p != FP32) for s in specs])
    n_a8 = np.array([sum(p != FP32 and p[1] == 8 for p in s) for s in specs])
    old = np.array([fact["names"][i] in in_main for i in multi])
    groups = {"all": np.ones(len(multi), bool), "in_main_sweep": old, "new": ~old}
    groups.update({f"lowest_activation_A{a}": low_a == a for a in (12, 10, 8)})
    groups.update({f"blocks_at_A8_{k}": n_a8 == k for k in range(4)})
    add = {"n_rate_points": len(fact["rates"]),
           "correlation_rate": float(np.corrcoef(obs_r.ravel(), pred_r.ravel())[0, 1]),
           "correlation_mse": float(np.corrcoef(obs_d.ravel(), pred_d.ravel())[0, 1]), "groups": {}}
    print(f"\n[additivity] {len(multi)} configurations with 2-3 quantized blocks; |observed - sum| in p.p.")
    for name, m in groups.items():
        g = {"n_configurations": int(m.sum()), "rate_error": stats(err_r[m]), "mse_error": stats(err_d[m]),
             "rate_observed_max_pct": float(obs_r[m].max()), "mse_observed_max_pct": float(obs_d[m].max()),
             "mse_bias_observed_minus_sum": float((obs_d[m] - pred_d[m]).mean())}
        add["groups"][name] = g
        print(f"  {name:24s} n={g['n_configurations']:4d}  rate p95 {g['rate_error']['p95']:5.2f} max "
              f"{g['rate_error']['max']:5.2f} | mse p95 {g['mse_error']['p95']:5.2f} max {g['mse_error']['max']:5.2f} "
              f"| mse bias {g['mse_bias_observed_minus_sum']:+.2f}")
    k = int(np.argmax(err_r.max(axis=1)))
    add["worst_rate"] = {"configuration": spec_label(fact["meta"][multi[k]]["spec"]),
                         "observed_pct": obs_r[k].tolist(), "sum_pct": pred_r[k].tolist()}
    report["additivity"] = add
    print(f"  correlation rate {add['correlation_rate']:.4f}, mse {add['correlation_mse']:.4f}")

    # 3. predicted map, on the main sweep and on the factorial
    report["predicted_map"] = {}
    for name, data, ref in (("main_sweep", main_d, main_d), ("factorial", fact, main_d)):
        R_, D_, _ = predict(data, ref, one)
        res = map_check(data, R_, D_, args.max_mse_ratio, lam, gam, star)
        report["predicted_map"][name] = res
        print(f"\n[predicted map, {name}] {res['n_candidates']} candidates")
        for cost in COSTS:
            c = res[cost]
            print(f"  {cost:5s} same winner {100*c['same_winner_share']:5.1f}% | extra cost p95 "
                  f"{c['extra_cost_pct']['p95']:.3f}% max {c['extra_cost_pct']['max']:.2f}% | streaming measured "
                  f"{c['streaming_measured']}, predicted {c['streaming_predicted']}")

    # 4. pruning: does the factorial beat the main sweep's map anywhere?
    new = [i for i, n in enumerate(fact["names"]) if n not in in_main]
    UD = np.hstack([main_d["D"], fact["D"][:, new]])
    UR = np.hstack([main_d["R"], fact["R"][:, new]])
    UC = np.hstack([main_d["C"], fact["C"][:, new]])
    labels = [spec_label(m["spec"]) for m in main_d["meta"]] + [spec_label(fact["meta"][i]["spec"]) for i in new]
    mf = main_d["names"].index("fp32")
    iu = np.nonzero((UD <= args.max_mse_ratio * main_d["D"][:, [mf]]).all(axis=0))[0]
    n_main = len(main_d["names"])
    in_sub = iu < n_main
    prune = {"n_new_configurations": len(new), "n_admissible_union": len(iu)}
    print(f"\n[pruning] main sweep + {len(new)} factorial configurations outside it")
    for cost in COSTS:
        Wu, Wm, saved = (np.empty((len(lam), len(gam)), dtype=int) for _ in range(3))
        saved = saved.astype(float)
        rows = np.arange(len(gam))
        for a, l in enumerate(lam):
            J = cost_row(UD[:, iu], UR[:, iu], UC[:, iu], l, gam, cost)[0]
            ku = np.argmin(J, axis=1)
            km = np.argmin(np.where(in_sub[None, :], J, np.inf), axis=1)
            Wu[a], Wm[a] = iu[ku], iu[km]
            saved[a] = 100 * (1 - J[rows, ku] / J[rows, km])
        won = Wu >= n_main
        top = sorted(zip(*np.unique(Wu[won], return_counts=True)), key=lambda x: -x[1])[:5]
        prune[cost] = {"new_winner_share": float(won.mean()),
                       "saved_cost_pct_where_new_wins": stats(saved[won]) if won.any() else None,
                       "streaming_union": labels[Wu[star]], "streaming_main": labels[Wm[star]],
                       "n_winners_union": int(len(np.unique(Wu))), "n_new_winners": int(len(np.unique(Wu[won]))),
                       "largest_new_winners": [{"configuration": labels[j], "plane_share": float(c / Wu.size),
                                                "kmaceq_px": float(UC[0, j])} for j, c in top]}
        s = prune[cost]["saved_cost_pct_where_new_wins"] or {"median": 0, "max": 0}
        print(f"  {cost:5s} new configurations win {100*won.mean():5.1f}% of the plane, saving median "
              f"{s['median']:.3f}% max {s['max']:.2f}% | streaming {labels[Wu[star]]} (main alone {labels[Wm[star]]})")
    report["pruning"] = prune

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
