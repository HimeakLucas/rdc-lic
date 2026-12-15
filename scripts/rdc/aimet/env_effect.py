"""Effect of the environment change on the quantities the RDC study reports.

Two sets of Kodak cells measured with the same in-house sweep, one per software
environment. The fp32 point is not the question - the winner map and the
invariants built on it are:

  winner map  - which of the configurations ever win, and on how much of the
                (lambda, gamma) plane the winner changes. Computed the way
                rdc_map.py does (published curve cost over the rate points), on
                each ruler's own centred grid and also on one shared grid, so a
                moved grid centre cannot pass for a moved winner;
  g_s rate    - every configuration that quantizes only g_s keeps dbpp = 0;
  fp32        - never wins;
  free C      - cheapest configuration within 1% of fp32 in rate and distortion.

    python scripts/rdc/aimet/env_effect.py
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codec_cost import curve_winners  # noqa: E402
from fig_free_complexity import best_free  # noqa: E402

RATES = ["D01-A040", "D10-A040", "D13-A040"]


def load(cell_dir, corpus):
    tables, prov = [], None
    for r in RATES:
        d = json.load(open(os.path.join(cell_dir, f"{corpus}__{r}.json")))
        tables.append({p["name"]: p for p in d["points"]})
        prov = d.get("provenance", prov)
    return tables, prov


def arrays(tables, names):
    D = np.array([[t[n]["mse"] for n in names] for t in tables])
    R = np.array([[t[n]["bpp"] for n in names] for t in tables])
    C = np.array([[t[n]["bops_px_dec"] for n in names] for t in tables]) / 1e9
    return D, R, C


def grid(D, R, C, span_db, n):
    Dm, Rm, Cm = D.mean(0), R.mean(0), C.mean(0)
    lam0 = (Dm.max() - Dm.min()) / max(Rm.max() - Rm.min(), 1e-12)
    gam0 = (Dm.max() - Dm.min()) / max(Cm.max() - Cm.min(), 1e-12)
    db = np.linspace(-span_db, span_db, n)
    return lam0 * 10 ** (db / 10), gam0 * 10 ** (db / 10), lam0, gam0


def g_s_rate_check(tables, names):
    """Configurations whose only quantized block is g_s, and their worst |dbpp|."""
    only = [n for n in names if n != "fp32"
            and all((v >= 32) == (b != "g_s") for b, v in tables[0][n]["bits"].items())]
    worst, exact = 0.0, 0
    for t in tables:
        base = t["fp32"]["per_image"]["bpp"]
        for n in only:
            d = max(abs(a - b) for a, b in zip(t[n]["per_image"]["bpp"], base))
            worst = max(worst, d)
            exact += d == 0
    return {"n_configs": len(only), "n_measurements": len(only) * len(tables),
            "n_exact_zero_per_image": exact, "max_abs_d_bpp_per_image": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results/rdc/cells", help="Cells of the reference env.")
    ap.add_argument("--new", default="results/rdc/cells_env_aimet", help="Cells of the aimet env.")
    ap.add_argument("--corpus", default="kodak")
    ap.add_argument("--span_db", type=float, default=40.0)
    ap.add_argument("--grid", type=int, default=400)
    ap.add_argument("--out", default="results/rdc/aimet/env_effect_kodak.json")
    args = ap.parse_args()

    old_t, old_prov = load(args.old, args.corpus)
    new_t, new_prov = load(args.new, args.corpus)
    names = sorted(set.intersection(*[set(t) for t in old_t + new_t]))
    print(f"{len(names)} configurations shared by both rulers, rate points {RATES}")

    Do, Ro, Co = arrays(old_t, names)
    Dn, Rn, Cn = arrays(new_t, names)
    assert np.array_equal(Co, Cn), "C axis differs: it should depend on MACs and bits only"

    shift = {
        "max_abs_d_bpp": float(np.abs(Rn - Ro).max()),
        "max_rel_d_bpp": float((np.abs(Rn - Ro) / Ro).max()),
        "max_rel_d_mse": float((np.abs(Dn - Do) / Do).max()),
        "n_cells_bpp_identical": int((Rn == Ro).sum()), "n_cells": int(Rn.size),
    }
    print(f"cloud shift: max |dbpp| {shift['max_abs_d_bpp']:.3e} (rel {shift['max_rel_d_bpp']:.2e}), "
          f"max rel dMSE {shift['max_rel_d_mse']:.2e}, "
          f"{shift['n_cells_bpp_identical']}/{shift['n_cells']} bpp values identical")

    maps = {}
    lo, go, lam0o, gam0o = grid(Do, Ro, Co, args.span_db, args.grid)
    ln, gn, lam0n, gam0n = grid(Dn, Rn, Cn, args.span_db, args.grid)
    maps["old_own"] = curve_winners(Do, Ro, Co, lo, go)
    maps["new_own"] = curve_winners(Dn, Rn, Cn, ln, gn)
    maps["new_on_old_grid"] = curve_winners(Dn, Rn, Cn, lo, go)

    def winners(W):
        return {names[i] for i in np.unique(W)}

    wo, wn, wn_fixed = winners(maps["old_own"]), winners(maps["new_own"]), winners(maps["new_on_old_grid"])
    share = lambda W, s: {n: float((W == names.index(n)).mean()) for n in sorted(s)}
    winmap = {
        "n_configs": len(names),
        "grid_centre_old": {"lambda0": lam0o, "gamma0": gam0o},
        "grid_centre_new": {"lambda0": lam0n, "gamma0": gam0n},
        "n_winners_old": len(wo), "n_winners_new": len(wn),
        "own_grids": {
            "n_configs_changing_winner_status": len(wo ^ wn),
            "lost": sorted(wo - wn), "gained": sorted(wn - wo),
            "plane_fraction_winner_changed": float((maps["old_own"] != maps["new_own"]).mean()),
        },
        "shared_old_grid": {
            "n_configs_changing_winner_status": len(wo ^ wn_fixed),
            "lost": sorted(wo - wn_fixed), "gained": sorted(wn_fixed - wo),
            "plane_fraction_winner_changed": float((maps["old_own"] != maps["new_on_old_grid"]).mean()),
        },
        "plane_share_old": share(maps["old_own"], wo),
        "plane_share_new": share(maps["new_own"], wn),
    }
    for k in ("own_grids", "shared_old_grid"):
        v = winmap[k]
        print(f"winner map ({k}): {len(wo)} -> {len(wn) if k == 'own_grids' else len(wn_fixed)} winners, "
              f"{v['n_configs_changing_winner_status']} of {len(names)} configs change status, "
              f"winner changes on {v['plane_fraction_winner_changed']*100:.2f}% of the plane; "
              f"lost {v['lost']} gained {v['gained']}")

    inv = {}
    for tag, tables, W in (("old", old_t, maps["old_own"]), ("new", new_t, maps["new_own"])):
        gs = g_s_rate_check(tables, names)
        fp32_wins = names.index("fp32") in set(np.unique(W).tolist())
        free = {}
        for tol in (0.01, 0.02):
            free[f"tol_{int(tol*100)}pc"] = dict(zip(
                ("config", "bops_saved_pct", "d_rate_pct", "d_mse_pct"), best_free(tables, names, tol)))
        inv[tag] = {"g_s_rate": gs, "fp32_wins": bool(fp32_wins), "free_complexity": free}
        f1 = free["tol_1pc"]
        print(f"[{tag}] g_s only: {gs['n_exact_zero_per_image']}/{gs['n_measurements']} with dbpp = 0 "
              f"(max {gs['max_abs_d_bpp_per_image']:.1e}) | fp32 wins: {fp32_wins} | "
              f"free C at 1%: -{f1['bops_saved_pct']:.1f}% BOPs via {f1['config']} "
              f"(drate {f1['d_rate_pct']:+.2f}%, dMSE {f1['d_mse_pct']:+.2f}%)")

    with open(args.out, "w") as fh:
        json.dump({"corpus": args.corpus, "rate_points": RATES,
                   "old": {"cells": args.old, "provenance": old_prov},
                   "new": {"cells": args.new, "provenance": new_prov},
                   "cloud_shift": shift, "winner_map": winmap, "invariants": inv}, fh, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
