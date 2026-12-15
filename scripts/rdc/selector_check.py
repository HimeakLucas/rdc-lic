"""Choosing each decoder block's precision from one-block measurements, checked against the full
decoder factorial.

The selector measures fp32 and each decoder block alone at its 9 pairs (28 configurations),
predicts rate and distortion of every combination as fp32 plus the sum of the single-block changes,
takes complexity exactly, and picks the combination of lowest predicted cost at each application.
Each pick is priced with measured values against the best measured combination, under the curve,
point and mean costs, next to other strategies: dominant block per axis, the 28 configurations as
they are, the uniform decoder, random draws, and the greedy menus when the main sweep is separate.
With additive rate and distortion the point and mean costs split per block; the script checks that
the per-block choice matches enumeration.

    python scripts/rdc/selector_check.py
    python scripts/rdc/selector_check.py --main "results/rdc/cells_wa_cheng2020/kodak__*.json" \
        --factorial "results/rdc/cells_wa_cheng2020/kodak__*.json" --out results/rdc/aimet/selector_check_cheng2020.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import BLOCKS, STREAMING, load, spec_label  # noqa: E402
from codec_cost import block_of, curve_cost_row  # noqa: E402

FP32 = (32, 32)
DEC = ["g_s", "hyper", "context"]
COSTS = ("curve", "point", "mean")


def spec_of(meta):
    return tuple(tuple(meta["spec"][b]) for b in BLOCKS)


def costs(D, R, C, lam, gam, cost):
    """Cost of every configuration at every application: (len(lam), len(gam), n).

    Costs are distances to the plane D + lambda R + gamma C = 0, as in the paper: curve is Eq. 9,
    point the best rate point, mean the mean over rate points.
    """
    out = np.empty((len(lam), len(gam), D.shape[1]))
    for a, l in enumerate(lam):
        if cost == "curve":
            out[a] = curve_cost_row(D, R, C, l, gam)
            continue
        s = (D[None] + l * R[None] + gam[:, None, None] * C[None]) / np.sqrt(1 + l * l + gam ** 2)[:, None, None]
        out[a] = s.min(axis=1) if cost == "point" else s.mean(axis=1)
    return out


def summary(extra):
    x = extra.ravel()
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()),
            "share_within_0.1pct": float((x <= 0.1).mean()), "share_within_1pct": float((x <= 1.0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/rdc/cells_wa/kodak__*.json", help="Cells with the one-block family.")
    ap.add_argument("--factorial", default="results/rdc/cells_wa_factorial/kodak__*.json",
                    help="Cells of the decoder factorial: the ground truth.")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0, help="Admissibility filter.")
    ap.add_argument("--step_db", type=float, default=1.0, help="Grid step of lambda and gamma, -60 to 40 dB.")
    ap.add_argument("--draws", type=int, default=500, help="Draws of the random strategy.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/rdc/aimet/selector_check.json")
    args = ap.parse_args()

    ref, fact = load(args.main, "dec"), load(args.factorial, "dec")
    if ref.get("rates") != fact.get("rates"):
        raise SystemExit("rate points differ between the two sweeps")
    D, R, C = fact["D"], fact["R"], fact["C"]
    n_rates = D.shape[0]
    col = {spec_of(m): i for i, m in enumerate(fact["meta"])}
    f, rf = fact["names"].index("fp32"), ref["names"].index("fp32")

    # the pairs of the factorial (g_a in FP32); the cells may also hold the uniform family
    options = [FP32] + sorted({spec_of(m)[BLOCKS.index("g_s")] for m in fact["meta"]
                               if m["family"] != "uniform" and spec_of(m)[BLOCKS.index("g_a")] == FP32} - {FP32},
                              reverse=True)
    # the one-block measurements: relative change of rate and MSE, per rate point
    rel_r = {b: {FP32: np.zeros(n_rates)} for b in DEC}
    rel_d = {b: {FP32: np.zeros(n_rates)} for b in DEC}
    for i, m in enumerate(ref["meta"]):
        if m["family"] != "one-block" or m["scheme"] != "tf_enhanced":
            continue
        s = spec_of(m)
        for b in DEC:
            p = s[BLOCKS.index(b)]
            if p != FP32:
                rel_r[b][p] = ref["R"][:, i] / ref["R"][:, rf] - 1
                rel_d[b][p] = ref["D"][:, i] / ref["D"][:, rf] - 1
    missing = [(b, p) for b in DEC for p in options if p not in rel_r[b]]
    if missing:
        raise SystemExit(f"one-block measurements missing: {missing}")

    # complexity per block and rate point (separately trained rate points may differ in width)
    mac_b = {b: np.zeros(n_rates) for b in DEC}
    for k, path in enumerate(fact["files"]):
        macs = json.load(open(path))["macs"]
        for name, v in macs["by_module_decoder"].items():
            mac_b[block_of(name)][k] += v / macs["pixels_mean"] / 1e3
    c_b = {b: {p: mac_b[b] * p[0] * p[1] / 1024 for p in options} for b in DEC}

    # the space: every combination, in factorial column order
    combos = list(itertools.product(options, repeat=len(DEC)))
    cols = np.array([col[(FP32,) + c] for c in combos])
    Dm, Rm, Cm = D[:, cols], R[:, cols], C[:, cols]
    if not np.allclose(Cm, np.stack([sum(c_b[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1)):
        raise SystemExit("complexity is not the sum of the blocks: check the MAC partition")
    Rp = R[:, [f]] * (1 + np.stack([sum(rel_r[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1))
    Dp = D[:, [f]] * (1 + np.stack([sum(rel_d[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1))
    # trivial predictor: each axis from its dominant block only
    Rt = R[:, [f]] * (1 + np.stack([rel_r["context"][c[2]] for c in combos], axis=1))
    Dt = D[:, [f]] * (1 + np.stack([rel_d["g_s"][c[0]] for c in combos], axis=1))

    lim = args.max_mse_ratio * D[:, [f]]
    adm = (Dm <= lim).all(axis=0)
    adm_pred, adm_triv = (Dp <= lim).all(axis=0), (Dt <= lim).all(axis=0)
    n_q = np.array([sum(p != FP32 for p in c) for c in combos])
    uniform = np.array([len(set(c)) == 1 for c in combos])
    in_main = np.array([fact["names"][j] in set(ref["names"]) for j in cols])
    menus_apply = args.main != args.factorial          # one sweep holding everything has no menus
    labels = [spec_label(fact["meta"][j]["spec"]) for j in cols]

    db = np.arange(-60, 40 + 1e-9, args.step_db)
    lam = gam = 10 ** (db / 10)
    star = (np.array([STREAMING[0]]), np.array([STREAMING[1]]))
    rng = np.random.default_rng(args.seed)
    report = {"main_cells": args.main, "factorial_cells": args.factorial, "rate_points": fact["rates"],
              "grid_step_db": args.step_db, "max_mse_ratio": args.max_mse_ratio, "n_combinations": len(combos),
              "n_admissible": int(adm.sum()), "draws": args.draws,
              "units": "extra cost in percent of the true optimum's cost J (all 1000 measured)", "costs": {}}
    print(f"{len(combos)} combinations, {adm.sum()} admissible; grid {len(db)} x {len(db)} applications")

    def pick(J, mask):
        return np.argmin(np.where(mask[None, None, :], J, np.inf), axis=-1)

    for cost in COSTS:
        Jt = costs(Dm, Rm, Cm, lam, gam, cost)
        best = np.where(adm[None, None, :], Jt, np.inf).min(axis=-1)
        priced = lambda k: 100 * (np.take_along_axis(Jt, k[..., None], -1)[..., 0] / best - 1)  # noqa: E731
        res = {}
        k_sel = pick(costs(Dp, Rp, Cm, lam, gam, cost), adm_pred)
        res["selector"] = summary(priced(k_sel))
        res["selector"]["pick_truly_inadmissible_share"] = float((~adm[k_sel]).mean())
        k_triv = pick(costs(Dt, Rt, Cm, lam, gam, cost), adm_triv)
        res["dominant"] = summary(priced(k_triv))
        res["one_block_only"] = summary(priced(pick(Jt, adm & (n_q <= 1))))
        res["uniform"] = summary(priced(pick(Jt, adm & (uniform | (n_q == 0)))))
        if menus_apply:
            res["menus"] = summary(priced(pick(Jt, adm & in_main)))
        draws = []
        others = np.nonzero(n_q > 0)[0]
        for _ in range(args.draws):
            mask = np.zeros(len(combos), bool)
            mask[0] = True                                   # fp32 is always measured
            mask[rng.choice(others, 27, replace=False)] = True
            draws.append(summary(priced(pick(Jt, adm & mask))))
        res["random"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        res["random"]["note"] = "mean over draws of each statistic"
        # streaming application, exactly
        Js = costs(Dm, Rm, Cm, *star, cost)[0, 0]
        Jp = costs(Dp, Rp, Cm, *star, cost)[0, 0]
        kt = int(np.argmin(np.where(adm, Js, np.inf)))
        kp = int(np.argmin(np.where(adm_pred, Jp, np.inf)))
        res["streaming"] = {"true": labels[kt], "selector": labels[kp], "selector_extra_pct": float(100 * (Js[kp] / Js[kt] - 1))}
        report["costs"][cost] = res
        print(f"\n[{cost}] extra cost over the true optimum, in % (share of the plane within 1%)")
        for name in ("selector", "dominant", "one_block_only", "uniform", "random", "menus")[:6 if menus_apply else 5]:
            x = res[name]
            print(f"  {name:15s} median {x['median']:7.3f}  p95 {x['p95']:7.3f}  max {x['max']:7.2f}  "
                  f"within 1%: {100*x['share_within_1pct']:5.1f}%")
        print(f"  streaming: true {res['streaming']['true']}, selector {res['streaming']['selector']} "
              f"(+{res['streaming']['selector_extra_pct']:.3f}%)")

    # separable form: same pick as enumerating the predictions, when the filter does not bind
    sep = {}
    for cost in ("point", "mean"):
        agree = binds = 0
        for a, l in enumerate(lam):
            for g_i, g in enumerate(gam):
                norm = np.sqrt(1 + l * l + g * g)
                per_rate = []
                for k in range(n_rates):
                    choice, total = [], (D[k, f] + l * R[k, f])
                    for b in DEC:
                        terms = {p: D[k, f] * rel_d[b][p][k] + l * R[k, f] * rel_r[b][p][k] + g * c_b[b][p][k] for p in options}
                        if cost == "mean":
                            terms = {p: np.mean([D[q, f] * rel_d[b][p][q] + l * R[q, f] * rel_r[b][p][q] + g * c_b[b][p][q]
                                                 for q in range(n_rates)]) for p in options}
                        p_best = min(options, key=terms.get)
                        choice.append(p_best)
                        total += terms[p_best]
                    per_rate.append((total, tuple(choice)))
                    if cost == "mean":
                        break                                # one choice serves every rate point
                c_sep = min(per_rate)[1]
                s_all = (Dp + l * Rp + g * Cm) / norm
                k_enum = int(np.argmin(s_all.min(axis=0) if cost == "point" else s_all.mean(axis=0)))
                agree += combos.index(c_sep) == k_enum
                binds += not adm_pred[combos.index(c_sep)]
        n = len(lam) * len(gam)
        sep[cost] = {"same_as_enumeration_share": agree / n, "filter_binds_share": binds / n,
                     "evaluations_per_application": n_rates * len(DEC) * len(options) if cost == "point" else len(DEC) * len(options) * n_rates,
                     "evaluations_enumerating": n_rates * len(combos)}
        print(f"\n[separable, {cost}] same pick as enumerating the predictions on {100*agree/n:.2f}% of the plane; "
              f"the filter binds (pick predicted inadmissible) on {100*binds/n:.1f}%")
    report["separable"] = sep

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
