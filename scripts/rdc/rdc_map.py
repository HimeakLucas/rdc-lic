"""Turn an RDC point cloud into the application-space map.

Each configuration is a point s_i = (D_i, R_i, C_i) and each application is a
pair of weights (lambda, gamma) giving the Lagrangian cost

    J_i(lambda, gamma) = D_i + lambda * R_i + gamma * C_i

The winner at that application is B = argmin_i J_i. Because J is LINEAR in the
three terms, a configuration can only ever win if it is a vertex of the lower
convex hull of the cloud: everything strictly inside the hull is beaten
everywhere, for every application. That is why a cloud of a hundred points
usually resolves to a handful of winners.

Units: R in bpp, D in MSE (8-bit range), C in GBOP/pixel. The (lambda, gamma)
grid is swept in dB and centred so the three terms are commensurate at 0 dB.

    python scripts/rdc/rdc_map.py --cloud results/rdc/cloud_kodak.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(__file__))
from codec_cost import curve_winners  # noqa: E402


def virgula(casas):
    return FuncFormatter(lambda v, _p: f"{v:.{casas}f}".replace(".", ","))


def winners(D, R, C, lam, gam):
    """Index of the minimum-cost configuration at every (lambda, gamma)."""
    J = D[None, None, :] + lam[:, None, None] * R[None, None, :] + gam[None, :, None] * C[None, None, :]
    return np.argmin(J, axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", default="results/rdc/cloud_kodak.json")
    ap.add_argument("--out_fig", default="results/rdc/mapa_aplicacao.png")
    ap.add_argument("--out_json", default="results/rdc/winners.json")
    ap.add_argument("--span_db", type=float, default=40.0)
    ap.add_argument("--grid", type=int, default=400)
    args = ap.parse_args()

    import glob as _glob
    files = sorted(_glob.glob(args.cloud)) or [args.cloud]
    clouds = [json.load(open(f)) for f in files]
    # Several files = the same corpus at several rate points; the cost of a
    # configuration is averaged over them, as the RDC paper aggregates a codec's
    # rate instantiations. Only configurations present in every file are kept.
    tables = [{p["name"]: p for p in c["points"]} for c in clouds]
    name = sorted(set.intersection(*[set(t) for t in tables]))
    # kept per rate point: the published curve cost weights the segments between
    # them, which a pre-averaged cloud can no longer reconstruct
    D_all = np.array([[t[n]["mse"] for n in name] for t in tables])
    R_all = np.array([[t[n]["bpp"] for n in name] for t in tables])
    C_all = np.array([[t[n]["bops_px_dec"] for n in name] for t in tables]) / 1e9
    D, R = D_all.mean(axis=0), R_all.mean(axis=0)
    C = C_all.mean(axis=0)  # GBOP/pixel
    wb = np.array([tables[0][n]["avg_wbits_dec"] for n in name])
    label = clouds[0].get("corpus", os.path.basename(args.cloud))
    print(f"{label}: {len(files)} rate point(s), {len(name)} shared configurations")

    # centre the sweep where the three terms are commensurate
    lam0 = (D.max() - D.min()) / max(R.max() - R.min(), 1e-12)
    gam0 = (D.max() - D.min()) / max(C.max() - C.min(), 1e-12)
    lam_db = np.linspace(-args.span_db, args.span_db, args.grid)
    gam_db = np.linspace(-args.span_db, args.span_db, args.grid)
    lam = lam0 * 10 ** (lam_db / 10)
    gam = gam0 * 10 ** (gam_db / 10)

    W = curve_winners(D_all, R_all, C_all, lam, gam)
    W_mean = winners(D, R, C, lam, gam)
    if D_all.shape[0] > 2:
        print(f"curve cost vs plain mean over rate points: differ on "
              f"{100*(W != W_mean).mean():.1f}% of the plane")
    uniq, counts = np.unique(W, return_counts=True)
    order = np.argsort(-counts)
    uniq, counts = uniq[order], counts[order]
    share = counts / W.size

    print(f"{len(name)} configurations -> {len(uniq)} ever win "
          f"({100*len(uniq)/len(name):.0f}% of the cloud); "
          f"{len(name)-len(uniq)} are beaten at every application")
    print(f"centre of sweep: lambda0 = {lam0:.4g} (MSE per bpp), gamma0 = {gam0:.4g} (MSE per GBOP/px)\n")
    for i, c, s in zip(uniq, counts, share):
        print(f"  {s*100:5.1f}%  {name[i]:36s} bpp {R[i]:.4f}  mse {D[i]:7.2f}  "
              f"C {C[i]:.3f} GBOP/px  wbits {wb[i]:5.2f}")

    if "fp32" in name:
        b = name.index("fp32")
        if b not in uniq:
            # fp32 losing everywhere is a result, not a bug: some quantized
            # configuration matches its distortion at a lower complexity.
            beat = [i for i in uniq if D[i] <= D[b] + 1e-2 and C[i] < C[b]]
            print(f"\n  fp32 never wins; matched at lower complexity by: "
                  f"{[name[i] for i in beat] or 'nothing (check the sweep span)'}")

    json.dump({
        "cloud": args.cloud, "n_points": len(name), "n_winners": int(len(uniq)),
        "lambda0_mse_per_bpp": lam0, "gamma0_mse_per_gbop": gam0,
        "span_db": args.span_db,
        "winners": [{"name": name[i], "plane_share": float(s), "bpp": float(R[i]),
                     "mse": float(D[i]), "gbop_px": float(C[i]),
                     "avg_wbits_dec": float(wb[i])} for i, s in zip(uniq, share)],
    }, open(args.out_json, "w"), indent=1)

    # ---- figure -------------------------------------------------------------
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2))
    fig.subplots_adjust(wspace=0.45)

    sc = ax1.scatter(R, D, c=wb, s=16, cmap="viridis", edgecolors="none")
    base = name.index("fp32")
    ax1.scatter(R[base], D[base], marker="*", s=120, facecolor="none",
                edgecolor="crimson", linewidth=1.0, label="fp32 (referência)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("taxa R (bpp)")
    ax1.set_ylabel("distorção D (MSE)")
    ax1.set_title("nuvem RDC das configurações", fontsize=8)
    ax1.legend(loc="lower right", frameon=False)
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label("bits/peso (dec.)", fontsize=7)

    # A legend of thirty-odd entries is unreadable and forces a categorical
    # palette past the ~10 hues anyone can tell apart, so only the configurations
    # that own a real share of the plane are named; the long tail shares one grey.
    TOP = 8
    head = list(uniq[:TOP])
    tail = list(uniq[TOP:])
    colours = list(plt.get_cmap("tab10")(np.linspace(0, 1, 10))[:len(head)])
    grey = (0.72, 0.72, 0.74, 1.0)
    palette = colours + [grey]
    remap = np.full_like(W, len(head))
    for k, i in enumerate(head):
        remap[W == i] = k
    ax2.imshow(remap.T, origin="lower", aspect="auto", interpolation="nearest",
               extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]],
               cmap=matplotlib.colors.ListedColormap(palette),
               vmin=-0.5, vmax=len(palette) - 0.5)
    ax2.set_xlabel(r"$\lambda$ (dB, peso da taxa)")
    ax2.set_ylabel(r"$\gamma$ (dB, peso da complexidade)")
    ax2.set_title("mapa do espaço de aplicações", fontsize=8)
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=5,
                          color=colours[k], label=f"{name[i]} ({s_*100:.0f}%)")
               for k, (i, s_) in enumerate(zip(head, share[:TOP]))]
    if tail:
        handles.append(plt.Line2D([], [], marker="s", linestyle="", markersize=5,
                                  color=grey,
                                  label=f"outras {len(tail)} vencedoras ({share[TOP:].sum()*100:.0f}%)"))
    # A viewer hunting for the reference model in this panel finds nothing, and the
    # grey tail is only the SMALL winners - so say outright that fp32 owns no region.
    if "fp32" in name and name.index("fp32") not in set(uniq):
        handles.append(plt.Line2D([], [], marker="x", linestyle="", markersize=6,
                                  markeredgewidth=1.7, color="crimson",
                                  label="fp32 — nenhuma região (0 % do plano)"))
    ax2.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    os.makedirs(os.path.dirname(args.out_fig), exist_ok=True)
    fig.savefig(args.out_fig, dpi=300, bbox_inches="tight")
    print(f"\nfigure -> {args.out_fig}\nwinners -> {args.out_json}")


if __name__ == "__main__":
    main()
