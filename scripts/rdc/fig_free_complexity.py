"""How much of the decoder's arithmetic is free?

For each corpus, finds the cheapest configuration whose rate AND distortion both
stay within a tolerance of the full-precision model, and plots how much of the
decoder's bit-operation budget that configuration removes. Two tolerances are
drawn side by side because the claim's strength depends on where the line is
put, and saying so is part of the result.

    export PYTHONPATH=src
    python scripts/rdc/fig_free_complexity.py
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
from matplotlib.ticker import FuncFormatter

ORDER = ["kodak", "xray", "oct", "retina", "documents", "dior", "rico"]
ROTULO = {"kodak": "Kodak", "xray": "raio-X", "oct": "OCT", "retina": "retina",
          "documents": "documentos", "dior": "DIOR (aéreo)", "rico": "RICO (tela)"}


def virgula(casas):
    return FuncFormatter(lambda v, _p: f"{v:.{casas}f}".replace(".", ","))


def load(cell_dir):
    cells = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(cell_dir, "*.json"))):
        d = json.load(open(path))
        cells[d["corpus"]][d["rate_point"]] = {p["name"]: p for p in d["points"]}
    return cells


def best_free(tables, names, tol):
    D = np.array([np.mean([t[n]["mse"] for t in tables]) for n in names])
    R = np.array([np.mean([t[n]["bpp"] for t in tables]) for n in names])
    C = np.array([tables[0][n]["bops_px_dec"] for n in names])
    i0 = names.index("fp32")
    ok = (D <= (1 + tol) * D[i0]) & (R <= (1 + tol) * R[i0])
    j = np.where(ok)[0][np.argmin(C[ok])]
    return names[j], 100 * (1 - C[j] / C[i0]), 100 * (R[j] - R[i0]) / R[i0], 100 * (D[j] - D[i0]) / D[i0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/rdc/cells")
    ap.add_argument("--out_fig", default="results/rdc/complexidade_gratis.png")
    ap.add_argument("--out_json", default="results/rdc/complexidade_gratis.json")
    args = ap.parse_args()

    cells = load(args.cells)
    corpora = [c for c in ORDER if c in cells]
    rates = sorted(set.intersection(*[set(cells[c]) for c in corpora]))
    names = sorted(set.intersection(*[set(cells[c][r]) for c in corpora for r in rates]))
    print(f"{len(corpora)} corpora, rate points {rates}, {len(names)} configurations")

    tols = [0.01, 0.02]
    out = {}
    for c in corpora:
        tables = [cells[c][r] for r in rates]
        out[c] = {f"tol_{int(t*100)}pc": dict(zip(
            ("config", "bops_saved_pct", "d_rate_pct", "d_mse_pct"), best_free(tables, names, t)))
            for t in tols}
        for t in tols:
            k = f"tol_{int(t*100)}pc"; v = out[c][k]
            print(f"  {c:11s} tol {int(t*100)}%  -{v['bops_saved_pct']:5.1f}% BOPs  "
                  f"Δtaxa {v['d_rate_pct']:+5.2f}%  Δdist {v['d_mse_pct']:+6.2f}%  {v['config']}")
    json.dump({"cells": args.cells, "rate_points": rates, "n_configs": len(names),
               "tolerances": tols, "per_corpus": out}, open(args.out_json, "w"), indent=1)

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 9})
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    y = np.arange(len(corpora))
    h = 0.38
    cores = ["#0E5A6E", "#7FB3C0"]
    for k, t in enumerate(tols):
        vals = [out[c][f"tol_{int(t*100)}pc"]["bops_saved_pct"] for c in corpora]
        ax.barh(y + (0.5 - k) * h, vals, height=h, color=cores[k],
                label=f"tolerância de {int(t*100)}% em taxa e distorção", zorder=3)
        for yi, v in zip(y + (0.5 - k) * h, vals):
            ax.text(v + 0.8, yi, f"{v:.1f}".replace(".", ",") + "%", va="center",
                    fontsize=7.5, color="#3A444E")
    ax.set_yticks(y); ax.set_yticklabels([ROTULO[c] for c in corpora])
    ax.invert_yaxis()
    ax.set_xlabel("operações de bit do decodificador eliminadas (%)")
    ax.set_xlim(0, 88)
    ax.xaxis.set_major_formatter(virgula(0))
    ax.grid(axis="x", color="#DBDFE4", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8, bbox_to_anchor=(1.0, -0.02))
    ax.set_title("Operações de bit eliminadas no decodificador, por corpus e tolerância",
                 fontsize=10.5, loc="left", pad=10)
    fig.savefig(args.out_fig, dpi=200, bbox_inches="tight")
    print(f"\nfigure -> {args.out_fig}")


if __name__ == "__main__":
    main()
