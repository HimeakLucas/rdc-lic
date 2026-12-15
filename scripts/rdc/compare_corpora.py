"""Does the winning quantization configuration depend on the image domain?

Reads the per-cell clouds written by sweep_all_corpora.py and builds one
application-space map per corpus on a SHARED (lambda, gamma) grid, so the maps
are directly comparable. The headline number is the fraction of the application
plane on which every corpus picks the same configuration: if that fraction is
high the choice travels across domains, and if it is low the domain is a real
axis of the problem.

Rate points are aggregated per configuration the way the RDC paper aggregates a
codec's rate instantiations - by mean (default) or by minimum cost.

    python scripts/rdc/compare_corpora.py --cells results/rdc/cells
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_cost import curve_winners  # noqa: E402


def load_cells(cell_dir):
    cells = defaultdict(dict)       # corpus -> rate -> {name: point}
    for path in sorted(glob.glob(os.path.join(cell_dir, "*.json"))):
        d = json.load(open(path))
        cells[d["corpus"]][d["rate_point"]] = {p["name"]: p for p in d["points"]}
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/rdc/cells")
    ap.add_argument("--rate_agg", choices=["curve", "mean", "min"], default="curve")
    ap.add_argument("--span_db", type=float, default=40.0)
    ap.add_argument("--grid", type=int, default=260)
    ap.add_argument("--out_fig", default="results/rdc/mapas_por_dominio.png")
    ap.add_argument("--out_json", default="results/rdc/comparacao_dominios.json")
    args = ap.parse_args()

    cells = load_cells(args.cells)
    if not cells:
        print(f"no cells in {args.cells}"); return

    # configurations measured in every corpus and every rate point
    common = None
    for corpus, rates in cells.items():
        for rate, pts in rates.items():
            common = set(pts) if common is None else common & set(pts)
    names = sorted(common)
    corpora = [c for c in ["kodak", "xray", "oct", "retina", "documents", "dior", "rico"]
               if c in cells]
    # Matched support on the rate axis too. A corpus that happens to have an extra
    # rate point on disk would otherwise be aggregated over a different set than
    # the rest, which silently makes the maps incomparable - the cells arrive one
    # at a time while the sweep runs, so this is the normal state, not an edge case.
    common_rates = None
    for corpus in corpora:
        rs = set(cells[corpus])
        common_rates = rs if common_rates is None else common_rates & rs
    rates_used = sorted(common_rates)
    dropped = {c: sorted(set(cells[c]) - common_rates) for c in corpora}
    dropped = {c: v for c, v in dropped.items() if v}
    if dropped:
        print(f"  matched support: using {rates_used}; "
              f"dropping extras {dropped}")
    print(f"{len(corpora)} corpora, {len(names)} shared configurations, "
          f"rate points on disk per corpus: {[len(cells[c]) for c in corpora]}")

    # R, D, C per corpus, aggregated over rate points
    RDC, WB = {}, {}
    for corpus in corpora:
        rates = cells[corpus]
        WB[corpus] = np.array([rates[rates_used[0]][n]["avg_wbits_dec"] for n in names])
        D = np.array([[rates[r][n]["mse"] for n in names] for r in rates_used])
        R = np.array([[rates[r][n]["bpp"] for n in names] for r in rates_used])
        C = np.array([[rates[r][n]["bops_px_dec"] for n in names] for r in rates_used]) / 1e9
        RDC[corpus] = (D, R, C)

    # one shared grid for every corpus, centred so the three terms are commensurate
    allD = np.concatenate([v[0].ravel() for v in RDC.values()])
    allR = np.concatenate([v[1].ravel() for v in RDC.values()])
    allC = np.concatenate([v[2].ravel() for v in RDC.values()])
    lam0 = (allD.max() - allD.min()) / max(allR.max() - allR.min(), 1e-12)
    gam0 = (allD.max() - allD.min()) / max(allC.max() - allC.min(), 1e-12)
    db = np.linspace(-args.span_db, args.span_db, args.grid)
    lam = lam0 * 10 ** (db / 10)
    gam = gam0 * 10 ** (db / 10)

    maps, winners_of = {}, {}
    for corpus in corpora:
        D, R, C = RDC[corpus]
        # J per rate point, then aggregated across rate points
        if args.rate_agg == "curve":
            # published curve cost (ICIP 2026, Eqs. 7-9); with two rate points it
            # coincides with the plain mean, with three it does not
            W = curve_winners(D, R, C, lam, gam)
        else:
            J = (D[:, None, None, :] + lam[None, :, None, None] * R[:, None, None, :]
                 + gam[None, None, :, None] * C[:, None, None, :])
            Jag = J.min(axis=0) if args.rate_agg == "min" else J.mean(axis=0)
            W = np.argmin(Jag, axis=2)
        maps[corpus] = W
        winners_of[corpus] = sorted({names[i] for i in np.unique(W)})
        print(f"  {corpus:10s} {len(winners_of[corpus]):3d} winners of {len(names)}")

    stack = np.stack([maps[c] for c in corpora])
    agree = float((stack == stack[0]).all(axis=0).mean())
    print(f"\nthe same configuration wins on every corpus over {agree*100:.1f}% of the plane")

    # An application whose winner destroys the image is a degenerate corner of the
    # plane: for extreme lambda or gamma the distortion term stops mattering and
    # a 2-bit model "wins". Agreement there is not informative, so the headline is
    # also reported over the region where every corpus's winner stays within 2x
    # its own fp32 MSE.
    usable = np.ones_like(stack[0], dtype=bool)
    for ci, corpus in enumerate(corpora):
        D, _R, _C = RDC[corpus]
        mse_cfg = D.mean(axis=0)
        base = mse_cfg[names.index("fp32")]
        ok = mse_cfg <= 2.0 * base
        usable &= ok[maps[corpus]]
    frac_usable = float(usable.mean())
    agree_usable = (float((stack == stack[0]).all(axis=0)[usable].mean())
                    if usable.any() else float("nan"))
    print(f"  region where every winner stays within 2x its fp32 MSE: "
          f"{frac_usable*100:.1f}% of the plane")
    print(f"  agreement inside that region: {agree_usable*100:.1f}%")

    pair = {}
    for a in corpora:
        for b in corpora:
            if a < b:
                pair[f"{a}|{b}"] = float((maps[a] == maps[b]).mean())
    if pair:
        worst = min(pair, key=pair.get); best = max(pair, key=pair.get)
        print(f"  most alike:  {best}  {pair[best]*100:.1f}%")
        print(f"  least alike: {worst}  {pair[worst]*100:.1f}%")
    else:
        print("  (only one corpus present - pairwise agreement needs at least two)")

    json.dump({"corpora": corpora, "n_configs": len(names), "rate_agg": args.rate_agg,
               "rate_points_used": rates_used,
               "lambda0": lam0, "gamma0": gam0, "span_db": args.span_db,
               "plane_agreement_all_corpora": agree,
               "usable_region_fraction": frac_usable,
               "plane_agreement_usable_region": agree_usable, "pairwise_agreement": pair,
               "winners_per_corpus": winners_of},
              open(args.out_json, "w"), indent=1)

    # ---- figure ------------------------------------------------------------
    # Identity colours do not scale: the union of winners runs to dozens, past
    # what any categorical palette can separate. So the first panel answers the
    # headline directly - how many DIFFERENT configurations win at each
    # application - and the per-corpus panels encode a property of the winner,
    # its mean weight precision, on one shared scale.
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.titlesize": 9, "axes.labelsize": 7.5})
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.5))
    fig.subplots_adjust(hspace=0.58, wspace=0.50)
    ext = [db[0], db[-1], db[0], db[-1]]

    ndiff = np.array([[len({maps[c][i, j] for c in corpora})
                       for j in range(args.grid)] for i in range(args.grid)])
    ax = axes[0, 0]
    im = ax.imshow(ndiff.T, origin="lower", aspect="auto", interpolation="nearest",
                   extent=ext, cmap="magma_r", vmin=1, vmax=len(corpora))
    ax.set_title(f"discordância\n({agree*100:.0f}% do plano concorda)")
    ax.set_xlabel(r"$\lambda$ (dB)"); ax.set_ylabel(r"$\gamma$ (dB)")
    cb = fig.colorbar(im, ax=ax, pad=0.03, ticks=range(1, len(corpora) + 1))
    cb.set_label("nº de configurações distintas", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)

    vmin = min(WB[c].min() for c in corpora)
    vmax = max(WB[c].max() for c in corpora)
    last = None
    for ax, corpus in zip(axes.ravel()[1:], corpora):
        field = WB[corpus][maps[corpus]]
        last = ax.imshow(field.T, origin="lower", aspect="auto", interpolation="nearest",
                         extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(corpus)
        ax.set_xlabel(r"$\lambda$ (dB)"); ax.set_ylabel(r"$\gamma$ (dB)")
    for ax in axes.ravel()[1 + len(corpora):]:
        ax.axis("off")
    cb2 = fig.colorbar(last, ax=axes.ravel()[1:].tolist(), pad=0.015, fraction=0.016)
    cb2.set_label("bits/peso médios do vencedor (decodificador)", fontsize=6.5)
    cb2.ax.tick_params(labelsize=6)

    fig.suptitle("a configuração vencedora depende do domínio: os sete corpora "
                 f"escolhem a mesma apenas em {agree*100:.0f}% do espaço de aplicações",
                 fontsize=10.5, y=1.02)
    fig.savefig(args.out_fig, dpi=200, bbox_inches="tight")
    print(f"\nfigure  -> {args.out_fig}\nnumbers -> {args.out_json}")


if __name__ == "__main__":
    main()
