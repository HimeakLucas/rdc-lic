"""Per-block views of the application map, on the decoder factorial.

  block maps   the pair the winner gives each decoder block, with the boundaries the selector
               (selector_check.py) predicts drawn over it
  gain map     the gain of per-block precision over the best uniform decoder, next to the selector's
               loss against the optimum
  agreement    whether every configuration within `tol` of the best gives a block the winner's pair
  minimum map  the cheapest pair each block can take while staying within `tol` of the best

    python scripts/rdc/block_maps.py --cost point|curve
"""
import argparse
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import BLOCKS, INK, INK2, MUTED, STREAMING, _label_region, load, pt, save, style  # noqa: E402
from selector_check import DEC, FP32, costs, spec_of  # noqa: E402
from tie_groups import spec_costs  # noqa: E402

# one-hue sequential ramp (blue 150 -> 700 of the reference palette): light = few bits, dark = many
RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1757ac",
        "#0e3d7e"]
BLOCK_NAME = {"g_s": "síntese ($g_s$)", "hyper": "hiper (síntese)", "context": "contexto", "g_a": "análise ($g_a$)"}
GAIN_EDGES = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 1e9]          # percent
GAIN_NAMES = ["< 0,1", "0,1–0,5", "0,5–1", "1–2", "2–5", "5–10", "> 10"]
GAIN_RAMP = ["#e6f0fd", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]


def pair_text(p):
    return "FP32" if tuple(p) == FP32 else f"{p[0]}/{p[1]}"


def factorial_space(main_pat, fact_pat):
    """Measured and predicted (D, R) of every decoder combination, its C, and the block options."""
    ref, fact = load(main_pat, "dec"), load(fact_pat, "dec")
    if ref.get("rates") != fact.get("rates"):
        raise SystemExit("rate points differ between the two sweeps")
    D, R, C = fact["D"], fact["R"], fact["C"]
    col = {spec_of(m): i for i, m in enumerate(fact["meta"])}
    f, rf = fact["names"].index("fp32"), ref["names"].index("fp32")
    # block options come from the decoder combinations only (one file may also hold the uniform family)
    options = [FP32] + sorted({spec_of(m)[BLOCKS.index("g_s")] for m in fact["meta"]
                               if m["family"] != "uniform" and spec_of(m)[BLOCKS.index("g_a")] == FP32} - {FP32},
                              reverse=True)
    zero = np.zeros(D.shape[0])
    rel_r = {b: {FP32: zero} for b in DEC}
    rel_d = {b: {FP32: zero} for b in DEC}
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
    combos = list(itertools.product(options, repeat=len(DEC)))
    cols = np.array([col[(FP32,) + c] for c in combos])
    rp = np.stack([sum(rel_r[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1)
    dp = np.stack([sum(rel_d[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1)
    return {"combos": combos, "options": options, "D": D[:, cols], "R": R[:, cols], "C": C[:, cols],
            "Dp": D[:, [f]] * (1 + dp), "Rp": R[:, [f]] * (1 + rp), "D_fp32": D[:, f]}


def sweep(space, lam, gam, cost, max_mse_ratio, tol):
    """Row by row over lambda: true winner, selector pick, best uniform, and per-block agreement."""
    D, R, C, Dp, Rp = space["D"], space["R"], space["C"], space["Dp"], space["Rp"]
    combos = space["combos"]
    lim = max_mse_ratio * space["D_fp32"][:, None]
    adm, adm_p = (D <= lim).all(axis=0), (Dp <= lim).all(axis=0)
    uniform = np.array([len(set(c)) == 1 for c in combos])
    opt = {b: np.array([space["options"].index(c[k]) for c in combos]) for k, b in enumerate(DEC)}
    _, order = block_ramp(space["options"])
    rank = {b: np.array([order.index(c[k]) for c in combos]) for k, b in enumerate(DEC)}
    shape = (len(lam), len(gam))
    win, pick = np.empty(shape, int), np.empty(shape, int)
    gain, loss = np.empty(shape), np.empty(shape)
    agree = {b: np.empty(shape, bool) for b in DEC}
    cheap = {b: np.empty(shape, int) for b in DEC}           # rank of the cheapest pair within tol, measured
    cheap_p = {b: np.empty(shape, int) for b in DEC}         # the same from the predicted costs
    n_near = np.empty(shape, int)
    for a, l in enumerate(lam):
        J_raw = costs(D, R, C, [l], gam, cost)[0]
        J = np.where(adm[None, :], J_raw, np.inf)
        Jp = np.where(adm_p[None, :], costs(Dp, Rp, C, [l], gam, cost)[0], np.inf)
        w, k = J.argmin(axis=1), Jp.argmin(axis=1)
        best = J[np.arange(len(gam)), w]
        win[a], pick[a] = w, k
        # the pick is priced at its measured cost, admissible or not (as in selector_check.py)
        loss[a] = 100 * (np.take_along_axis(J_raw, k[:, None], 1)[:, 0] / best - 1)
        gain[a] = 100 * (J[:, uniform].min(axis=1) / best - 1)
        near = J <= (1 + tol) * best[:, None]
        near_p = Jp <= (1 + tol) * Jp[np.arange(len(gam)), k][:, None]
        n_near[a] = near.sum(axis=1)
        for b in DEC:
            agree[b][a] = ~(near & (opt[b][None, :] != opt[b][w][:, None])).any(axis=1)
            cheap[b][a] = np.where(near, rank[b][None, :], 99).min(axis=1)
            cheap_p[b][a] = np.where(near_p, rank[b][None, :], 99).min(axis=1)
    return {"win": win, "pick": pick, "gain": gain, "loss": loss, "agree": agree, "n_near": n_near,
            "opt": opt, "rank": rank, "order": order, "cheap": cheap, "cheap_p": cheap_p,
            "pick_inadmissible": float((~adm[pick]).mean())}


def main_sweep_agreement(cells, lam, gam, cost, max_mse_ratio, tol):
    """The same agreement on the main sweep (166 configurations, calibration schemes folded in)."""
    data = load(cells, "dec")
    D, R, C, names, meta = data["D"], data["R"], data["C"], data["names"], data["meta"]
    fp = names.index("fp32")
    adm = (D <= max_mse_ratio * D[:, [fp]]).all(axis=0)
    keys = [spec_of(m) for m in meta]
    uniq = sorted(set(keys))
    sid = np.array([uniq.index(k) for k in keys])
    idx = np.nonzero(adm)[0]
    sids, J = spec_costs(D, R, C, idx, sid[idx], lam, gam, cost)
    J = J.reshape(-1, len(sids))
    w = J.argmin(axis=1)
    near = J <= (1 + tol) * J[np.arange(len(w)), w][:, None]
    out = {"n_configurations": len(sids), "several_within_tol": float((near.sum(axis=1) > 1).mean())}
    for k, b in enumerate(BLOCKS):
        p = np.array([hash(uniq[s][k]) for s in sids])
        out[b] = float((~(near & (p[None, :] != p[w][:, None])).any(axis=1)).mean())
    return out


def block_ramp(options):
    """Colour of each option, ordered by b_w x b_a (FP32 darkest)."""
    order = sorted(options, key=lambda p: (p[0] * p[1], p[0]))
    return {p: RAMP[i] for i, p in enumerate(order)}, order


PRED = "#eb6834"      # second categorical slot of the reference palette: the predicted boundaries


def draw_pred_edges(ax, lab, lam_db, gam_db):
    """Boundaries of a label field, drawn as thin solid segments along the cell edges."""
    dl, dg = lam_db[1] - lam_db[0], gam_db[1] - gam_db[0]
    segs = []
    vi, vj = np.nonzero(lab[1:, :] != lab[:-1, :])           # vertical edges (between lambda columns)
    for i, j in zip(vi, vj):
        x = lam_db[i] + dl / 2
        segs.append([(x, gam_db[j] - dg / 2), (x, gam_db[j] + dg / 2)])
    hi, hj = np.nonzero(lab[:, 1:] != lab[:, :-1])
    for i, j in zip(hi, hj):
        y = gam_db[j] + dg / 2
        segs.append([(lam_db[i] - dl / 2, y), (lam_db[i] + dl / 2, y)])
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(segs, colors=PRED, linewidths=1.0, zorder=4))


def white_edges(ax, lab, lam_db, gam_db):
    edge = np.zeros(lab.shape, bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    over = np.zeros(lab.shape + (4,))
    over[edge] = (1, 1, 1, 1)
    ax.imshow(over.transpose(1, 0, 2), origin="lower", aspect="auto", interpolation="nearest",
              extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], zorder=2)


def star(ax, **kw):
    ax.plot([10 * np.log10(STREAMING[0])], [10 * np.log10(STREAMING[1])], marker="*", markersize=kw.get("ms", 11),
            color=INK, markeredgecolor="#ffffff", markeredgewidth=0.9, linestyle="", zorder=6)


def fig_block_maps(res, space, lam_db, gam_db, kind, path, field="win", tol=0.01):
    """field 'win': the pair of the true winner; 'cheap': the cheapest pair the block can take within tol."""
    order = res["order"]
    colour_of = {p: RAMP[i] for i, p in enumerate(order)}
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.1), sharey=True, gridspec_kw={"wspace": 0.07})
    ext = [lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]]
    hit, used = {}, set()
    for ax, b in zip(axes, DEC):
        if field == "win":
            true, pred = res["rank"][b][res["win"]], res["rank"][b][res["pick"]]
        else:
            true, pred = res["cheap"][b], res["cheap_p"][b]
        used |= set(np.unique(true).tolist())
        ax.imshow(true.T, origin="lower", aspect="auto", interpolation="nearest", extent=ext,
                  cmap=ListedColormap(RAMP), vmin=-0.5, vmax=len(RAMP) - 0.5, zorder=1)
        white_edges(ax, true, lam_db, gam_db)
        draw_pred_edges(ax, pred, lam_db, gam_db)
        for r in np.unique(true):
            _label_region(ax, true == r, lam_db, gam_db, pair_text(order[r]), "#ffffff" if r >= 5 else INK,
                          fontsize=7.4, min_depth=7, keep_clear=4.0)
        star(ax)
        hit[b] = float((true == pred).mean())
        ax.set_title(BLOCK_NAME[b], loc="left", color=INK, fontsize=9, pad=15)
        ax.text(0, 1.012, f"previsão = medido em {pt(100 * hit[b])}% do plano", transform=ax.transAxes,
                fontsize=6.8, color=INK2, va="bottom")
        ax.set_xlabel(r"$\lambda$ (dB)   peso da taxa $\rightarrow$")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    axes[0].set_ylabel(r"$\gamma$ (dB)   peso da complexidade $\rightarrow$")
    if field == "win":
        head = f"Os bits que a vencedora dá a cada bloco — {kind}"
        sub = ("cor: pesos/ativações do ótimo medido entre as 1000 combinações · linha laranja: fronteiras previstas "
               "pelo seletor (28 medições) · ★ streaming")
    else:
        head = f"O mínimo de bits de cada bloco sem passar de {pt(100 * tol, 0)}% do ótimo — {kind}"
        sub = (f"cor: o par mais barato do bloco entre as combinações a até {pt(100 * tol, 0)}% do melhor custo "
               "(medido) · linha laranja: o mesmo, previsto pela soma (28 medições) · ★ streaming")
    fig.suptitle(head, x=0.125, ha="left", y=1.05, fontsize=10, color=INK)
    fig.text(0.125, 0.985, sub, fontsize=7, color=INK2, ha="left")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=colour_of[order[r]],
                          label=pair_text(order[r])) for r in sorted(used)]
    handles.append(plt.Line2D([], [], color=PRED, linewidth=1.2, label="fronteira prevista"))
    leg = axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.0), frameon=False,
                          title="pesos/ativações\n(claro = mais barato)", alignment="left", fontsize=7)
    leg.get_title().set_fontsize(7)
    leg.get_title().set_color(INK2)
    save(fig, path)
    return hit


def fig_gain(res, lam_db, gam_db, kind, path):
    cmap, norm = ListedColormap(GAIN_RAMP), BoundaryNorm(GAIN_EDGES, len(GAIN_RAMP))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, gridspec_kw={"wspace": 0.06})
    ext = [lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]]
    ia = np.argmin(abs(lam_db - 10 * np.log10(STREAMING[0])))
    ig = np.argmin(abs(gam_db - 10 * np.log10(STREAMING[1])))
    panels = [("gain", "ganho sobre o melhor decodificador uniforme",
               f"máx {pt(np.nanmax(res['gain']))}% · no streaming {pt(res['gain'][ia, ig], 1)}%"),
              ("loss", "perda do seletor (28 medições) para o ótimo",
               f"máx {pt(np.nanmax(res['loss']), 2)}% · no streaming {pt(res['loss'][ia, ig], 2)}%")]
    for ax, (key, title, sub) in zip(axes, panels):
        v = np.nan_to_num(res[key], nan=0.0)
        ax.imshow(v.T, origin="lower", aspect="auto", interpolation="nearest", extent=ext, cmap=cmap, norm=norm)
        star(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=8.6, pad=15)
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=6.8, color=INK2, va="bottom")
        ax.set_xlabel(r"$\lambda$ (dB)   peso da taxa $\rightarrow$")
    axes[0].set_ylabel(r"$\gamma$ (dB)   peso da complexidade $\rightarrow$")
    fig.suptitle(f"Quanto vale escolher a precisão por bloco, e quanto custa prevê-la — {kind}", x=0.125,
                 ha="left", y=1.05, fontsize=10, color=INK)
    fig.text(0.125, 0.985, "custo a mais, em % do melhor custo entre as 1000 combinações do decodificador · "
             "mesma escala nos dois painéis · ★ streaming", fontsize=7, color=INK2, ha="left")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=c, label=n)
               for c, n in zip(GAIN_RAMP, GAIN_NAMES)]
    leg = axes[-1].legend(handles=handles[::-1], loc="upper left", bbox_to_anchor=(1.03, 1.0), frameon=False,
                          title="custo a mais (%)", alignment="left", fontsize=7)
    leg.get_title().set_fontsize(7)
    leg.get_title().set_color(INK2)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", default="results/rdc/cells_wa/kodak__*.json")
    ap.add_argument("--factorial", default="results/rdc/cells_wa_factorial/kodak__*.json")
    ap.add_argument("--cost", choices=("curve", "point", "mean"), default="point")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0)
    ap.add_argument("--tol", type=float, default=0.01, help="Near-tie tolerance of the agreement check.")
    ap.add_argument("--grid", type=int, default=300)
    ap.add_argument("--lam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--gam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--out_dir", default="results/rdc/mapa_blocos")
    args = ap.parse_args()

    lam_db = np.linspace(*args.lam_db, args.grid)
    gam_db = np.linspace(*args.gam_db, args.grid)
    lam, gam = 10 ** (lam_db / 10), 10 ** (gam_db / 10)
    kind = {"curve": "custo de curva", "point": "custo por ponto", "mean": "custo médio"}[args.cost]

    space = factorial_space(args.main, args.factorial)
    res = sweep(space, lam, gam, args.cost, args.max_mse_ratio, args.tol)
    several = float((res["n_near"] > 1).mean())
    agree_f = {b: float(res["agree"][b].mean()) for b in DEC}
    all3 = float(np.logical_and.reduce([res["agree"][b] for b in DEC]).mean())
    print(f"[{args.cost}] factorial, {args.grid}^2 grid, tol {100*args.tol:g}%")
    print(f"  several configurations within tol: {100*several:.1f}% of the plane")
    print("  all near-ties give the block the winner's pair: " +
          ", ".join(f"{b} {100*v:.1f}%" for b, v in agree_f.items()) + f"; all three blocks {100*all3:.1f}%")

    agree_m = None
    if args.cost in ("curve", "point"):
        agree_m = main_sweep_agreement(args.main, lam, gam, args.cost, args.max_mse_ratio, args.tol)
        print(f"  main sweep: several within tol {100*agree_m['several_within_tol']:.1f}%; block agreement " +
              ", ".join(f"{b} {100*agree_m[b]:.1f}%" for b in BLOCKS))

    style()
    tag = {"curve": "curva", "point": "ponto", "mean": "media"}[args.cost]
    os.makedirs(args.out_dir, exist_ok=True)
    hit = fig_block_maps(res, space, lam_db, gam_db, kind, os.path.join(args.out_dir, f"mapa_blocos_{tag}.png"))
    hit_cheap = fig_block_maps(res, space, lam_db, gam_db, kind, os.path.join(args.out_dir, f"mapa_blocos_minimo_{tag}.png"),
                               field="cheap", tol=args.tol)
    fig_gain(res, lam_db, gam_db, kind, os.path.join(args.out_dir, f"mapa_ganho_{tag}.png"))
    gain, loss = res["gain"], np.nan_to_num(res["loss"], nan=0.0)
    ia = np.argmin(abs(lam_db - 10 * np.log10(STREAMING[0])))
    ig = np.argmin(abs(gam_db - 10 * np.log10(STREAMING[1])))
    summary = {"cells_main": args.main, "cells_factorial": args.factorial, "cost": args.cost,
               "max_mse_ratio": args.max_mse_ratio, "grid": args.grid, "lambda_db": list(args.lam_db),
               "gamma_db": list(args.gam_db), "tol": args.tol,
               "agreement": {"factorial": {"several_within_tol": several, "blocks": agree_f, "all_three": all3},
                             "main_sweep": agree_m,
                             "meaning": "share of the plane where every configuration within tol of the best cost "
                                        "gives the block the same pair as the winner"},
               "selector_hits_block_pair": hit, "prediction_hits_cheapest_pair_within_tol": hit_cheap, "selector_pick_truly_inadmissible": res["pick_inadmissible"],
               "gain_over_best_uniform_pct": {"median": float(np.median(gain)), "p95": float(np.percentile(gain, 95)),
                                              "max": float(gain.max()), "share_above_1pct": float((gain > 1).mean()),
                                              "share_above_5pct": float((gain > 5).mean()),
                                              "streaming": float(gain[ia, ig])},
               "selector_loss_pct": {"median": float(np.median(loss)), "p95": float(np.percentile(loss, 95)),
                                     "max": float(loss.max()), "streaming": float(loss[ia, ig])}}
    print(f"  selector hits the block pair: " + ", ".join(f"{b} {100*v:.1f}%" for b, v in hit.items()))
    print(f"  prediction hits the cheapest pair within tol: " + ", ".join(f"{b} {100*v:.1f}%" for b, v in hit_cheap.items()))
    print(f"  gain over best uniform: median {summary['gain_over_best_uniform_pct']['median']:.2f}%, "
          f"p95 {summary['gain_over_best_uniform_pct']['p95']:.2f}%, max {gain.max():.2f}%, "
          f"> 1% on {100*(gain > 1).mean():.1f}% of the plane, streaming {gain[ia, ig]:.2f}%")
    print(f"  selector loss: median {np.median(loss):.3f}%, p95 {np.percentile(loss, 95):.3f}%, max {loss.max():.3f}%")
    with open(os.path.join(args.out_dir, f"blocos_{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"json -> {os.path.join(args.out_dir, f'blocos_{tag}.json')}")


if __name__ == "__main__":
    main()
