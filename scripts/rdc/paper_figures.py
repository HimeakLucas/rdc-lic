"""Figures, tables and numbers for the paper, in English at IEEE column width.

  fig_blocks      each block alone: change of rate against change of MSE
  fig_maps        application maps under the curve and point costs, coloured by the winner's complexity
  fig_additivity  measured against summed single-block changes, decoder factorial
  fig_selector    extra cost of the best uniform decoder and of the selector over the optimum
Tables are written as LaTeX fragments and every quoted number to paper_numbers.json.

    python scripts/rdc/paper_figures.py                  # -> results/rdc/artigo/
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
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import (BLOCKS, STREAMING, load, near_ties, pointwise_dominated,  # noqa: E402
                             spec_label, winners_map)
from codec_cost import block_of  # noqa: E402
from factorial_check import one_block_columns, predict  # noqa: E402
from selector_check import DEC, FP32, costs, spec_of  # noqa: E402

COL, PAGE = 3.45, 7.16                       # IEEE column and page widths, inches
INK, INK2, MUTED, AXIS, GRID = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9"
BLOCK_COLOUR = {"g_s": "#2a78d6", "hyper": "#eb6834", "context": "#1baf7a", "g_a": MUTED}
BLOCK_NAME = {"g_a": r"analysis $g_a$ (encoder only)", "g_s": r"synthesis $g_s$",
              "hyper": "hyperprior", "context": "context model"}
BLOCK_MARK = {"g_a": "o", "g_s": "o", "hyper": "s", "context": "D"}
C_EDGES = [15, 20, 25, 30, 40, 60, 100, 350]                     # kMAC-eq/px classes of the winner
C_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
C_NAMES = ["< 20", "20–25", "25–30", "30–40", "40–60", "60–100", "> 100"]
X_EDGES = [0, 0.1, 1, 3, 10, 30]                                 # extra-cost classes, percent
X_RAMP = ["#fdf0e8", "#f9c9a8", "#f39563", "#dc5f22", "#9c3f0e"]
X_NAMES = ["< 0.1", "0.1–1", "1–3", "3–10", "> 10"]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "text.color": INK, "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"figure -> {os.path.join(out, name)}.pdf")


def psnr_table(files):
    """name -> mean PSNR per rate point (the cells keep it; load() does not)."""
    tables = [{p["name"]: p["psnr"] for p in json.load(open(f))["points"]} for f in files]
    return {n: np.array([t[n] for t in tables]) for n in tables[0] if all(n in t for t in tables)}


def bd_rate(r_ref, p_ref, r_test, p_test):
    """Bjontegaard delta rate in percent: PCHIP of log-rate over PSNR, on the common PSNR range."""
    lo, hi = max(p_ref.min(), p_test.min()), min(p_ref.max(), p_test.max())
    if hi <= lo:
        return float("nan")
    a = np.argsort(p_ref)
    b = np.argsort(p_test)
    fa = PchipInterpolator(p_ref[a], np.log(r_ref[a])).antiderivative()
    fb = PchipInterpolator(p_test[b], np.log(r_test[b])).antiderivative()
    diff = ((fb(hi) - fb(lo)) - (fa(hi) - fa(lo))) / (hi - lo)
    return float(100 * (np.exp(diff) - 1))


def setup_specs(data, max_mse_ratio):
    """Admissible points and one configuration per spec (calibration schemes are alternatives)."""
    D, names, meta = data["D"], data["names"], data["meta"]
    fp = names.index("fp32")
    adm = (D <= max_mse_ratio * D[:, [fp]]).all(axis=0)
    key = [spec_of(m) for m in meta]
    uniq = sorted(set(key))
    spec_id = np.array([uniq.index(k) for k in key])
    return fp, adm, spec_id, [dict(zip(BLOCKS, k)) for k in uniq]


def axes_db(ax, xlabel=True, ylabel=True):
    ax.set_xlim(-60, 40)
    ax.set_ylim(-60, 40)
    ax.set_xticks([-60, -40, -20, 0, 20, 40])
    ax.set_yticks([-60, -40, -20, 0, 20, 40])
    if xlabel:
        ax.set_xlabel(r"$\lambda$ (dB)")
    if ylabel:
        ax.set_ylabel(r"$\gamma$ (dB)")


def star(ax, size=9):
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ax.plot([sx], [sy], marker="*", markersize=size, color=INK, markeredgecolor="white",
            markeredgewidth=0.7, linestyle="", zorder=6)
    return sx, sy


# --------------------------------------------------------------------------- figure 1
def fig_blocks(main, out):
    """Each block quantized alone: mean change of rate against mean change of MSE over the rate points."""
    D, R, names, meta = main["D"], main["R"], main["names"], main["meta"]
    fp = names.index("fp32")
    rows = []
    for i, m in enumerate(meta):
        if m["family"] != "one-block" or m["scheme"] != "tf_enhanced":
            continue
        s = spec_of(m)
        b = next(BLOCKS[k] for k in range(len(BLOCKS)) if s[k] != FP32)
        p = s[BLOCKS.index(b)]
        rows.append({"block": b, "pair": f"W{p[0]}A{p[1]}",
                     "rate_pct": float(100 * np.mean(R[:, i] / R[:, fp] - 1)),
                     "mse_pct": float(100 * np.mean(D[:, i] / D[:, fp] - 1)),
                     "rate_pct_exact_zero_all_images": bool(np.all(R[:, i] == R[:, fp]))})

    fig, ax = plt.subplots(figsize=(COL, 2.35))
    th = 0.1
    for b in ["g_a", "g_s", "hyper", "context"]:
        pts = [r for r in rows if r["block"] == b]
        x = [r["mse_pct"] for r in pts]
        y = [r["rate_pct"] for r in pts]
        hollow = b == "g_a"
        ax.scatter(x, y, s=16 if not hollow else 14, marker=BLOCK_MARK[b], label=BLOCK_NAME[b], zorder=3,
                   facecolors="none" if hollow else BLOCK_COLOUR[b],
                   edgecolors=BLOCK_COLOUR[b] if hollow else "white", linewidths=0.7 if hollow else 0.5)
    ax.set_xscale("symlog", linthresh=th, linscale=0.6)
    ax.set_yscale("symlog", linthresh=th, linscale=0.6)
    ticks = [0, 0.1, 1, 10, 100]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["0", "0.1", "1", "10", "100"])
    ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
    ax.set_xlim(-0.03, 300)
    ax.set_ylim(-0.03, 300)
    ax.set_xlabel("change of MSE vs. FP32 (%)")
    ax.set_ylabel("change of rate vs. FP32 (%)")
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    exact = all(r["rate_pct_exact_zero_all_images"] for r in rows if r["block"] == "g_s")
    if exact:
        ax.text(1.0, 0.012, "rate change exactly 0 on every image", fontsize=5.8, color=INK2, ha="left", va="bottom")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.3, labelspacing=0.3)
    save(fig, out, "fig_blocks")
    return rows


# --------------------------------------------------------------------------- figure 2
def map_panel(ax, W_spec, C_of, lam_db, gam_db, dominated=None):
    lut = np.zeros(int(W_spec.max()) + 1)
    for s, c in C_of.items():
        lut[s] = c
    norm = BoundaryNorm(C_EDGES, len(C_RAMP))
    im = ax.imshow(lut[W_spec].T, origin="lower", aspect="auto", interpolation="nearest",
                   extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], cmap=ListedColormap(C_RAMP), norm=norm)
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    for s in np.unique(W_spec):
        ax.contour(L, G, (W_spec == s).astype(float), levels=[0.5], colors=["white"], linewidths=0.35)
    if dominated is not None and dominated.any():
        with plt.rc_context({"hatch.linewidth": 0.4, "hatch.color": "white"}):
            ax.contourf(L, G, dominated.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    return im


def fig_maps(main, out, max_mse_ratio, grid):
    D, R, C, names, meta = main["D"], main["R"], main["C"], main["names"], main["meta"]
    ps = psnr_table(main["files"])
    fp, adm, spec_id, specs = setup_specs(main, max_mse_ratio)
    idx = np.nonzero(adm)[0]
    lam_db = gam_db = np.linspace(-60, 40, grid)
    lam = gam = 10 ** (lam_db / 10)
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ia, ig = np.argmin(abs(lam_db - sx)), np.argmin(abs(gam_db - sy))
    dominated = pointwise_dominated(D, R, C, idx)
    family = np.array([m["family"] for m in meta])
    res, maps = {}, {}
    for cost in ("curve", "point"):
        W_local, _, _ = winners_map(D[:, idx], R[:, idx], C[:, idx], lam, gam, cost)
        W_point = idx[W_local]
        W_spec = spec_id[W_point]
        win = np.unique(W_spec)
        C_of = {int(s): float(C[0, np.nonzero(spec_id == s)[0][0]]) for s in win}
        s_star = int(W_spec[ia, ig])
        i_star = int(W_point[ia, ig])
        dom = np.isin(W_point, list(dominated))
        res[cost] = {
            "n_winners": int(len(win)),
            "share_by_family": {f: float((family[W_point] == f).mean()) for f in sorted(set(family))},
            "fp32_wins_share": float((W_point == fp).mean()),
            "dominated_wins_share": float(dom.mean()),
            "share_winner_below_40_kmaceq": float(np.mean(np.vectorize(C_of.get)(W_spec) < 40)),
            "streaming": {"winner": spec_label(specs[s_star]), "kmaceq_px": C_of[s_star],
                          "times_below_fp32": float(C[0, fp] / C_of[s_star]),
                          "rate_change_pct": float(100 * np.mean(R[:, i_star] / R[:, fp] - 1)),
                          "psnr_change_db": float(np.mean(ps[names[i_star]] - ps["fp32"]))},
        }
        ties = near_ties(D, R, C, idx, spec_id, lam, gam, cost)
        res[cost]["near_ties_1pct"] = {"share_more_than_one": float((ties > 1).mean()),
                                       "median": float(np.median(ties)), "max": int(ties.max())}
        maps[cost] = (W_spec, C_of, dom)
    n_spec_adm = len({int(spec_id[i]) for i in idx})

    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.55), sharey=True,
                             gridspec_kw={"wspace": 0.1})
    titles = {"curve": "(a) curve cost", "point": "(b) point cost (best rate point)"}
    for ax, cost in zip(axes, ("curve", "point")):
        W_spec, C_of, dom = maps[cost]
        im = map_panel(ax, W_spec, C_of, lam_db, gam_db, dominated=dom if cost == "curve" else None)
        axes_db(ax, ylabel=cost == "curve")
        ax.set_title(f"{titles[cost]}: {res[cost]['n_winners']} winners", loc="left", color=INK)
        star(ax)
        st = res[cost]["streaming"]
        ax.annotate(f"streaming: {st['winner']}\n{st['kmaceq_px']:.1f} kMAC-eq/px, "
                    f"{st['rate_change_pct']:+.2f}% rate, {st['psnr_change_db']:+.2f} dB".replace("-", "\u2212"),
                    xy=(sx, sy), xytext=(-57, 33), fontsize=6, color=INK, ha="left", va="top", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AXIS, lw=0.5),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0, shrinkB=4))
    cb = fig.colorbar(im, ax=axes, pad=0.015, fraction=0.03, spacing="uniform")
    cb.set_ticks([np.sqrt(C_EDGES[k] * C_EDGES[k + 1]) for k in range(len(C_NAMES))])
    cb.set_ticklabels(C_NAMES)
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("winner's decoder complexity (kMAC-eq/px)", color=INK2, fontsize=6.5)
    cb.outline.set_edgecolor(AXIS)
    save(fig, out, "fig_maps")
    res["n_admissible_configurations"] = n_spec_adm
    res["n_configurations"] = len(specs)
    res["grid"] = grid
    return res


# --------------------------------------------------------------------------- figure 3
def fig_additivity(main, fact, out):
    one = one_block_columns(main)
    Rp, Dp, multi = predict(fact, main, one)
    f = fact["names"].index("fp32")
    R, D = fact["R"], fact["D"]
    obs_r = 100 * (R[:, multi] / R[:, [f]] - 1)
    obs_d = 100 * (D[:, multi] / D[:, [f]] - 1)
    sum_r = 100 * (Rp[:, multi] / R[:, [f]] - 1)
    sum_d = 100 * (Dp[:, multi] / D[:, [f]] - 1)
    err_r, err_d = np.abs(obs_r - sum_r), np.abs(obs_d - sum_d)
    nums = {"n_configurations": len(multi), "n_points": int(obs_r.size),
            "rate": {"median_abs_err_pp": float(np.median(err_r)), "p95_abs_err_pp": float(np.percentile(err_r, 95)),
                     "max_abs_err_pp": float(err_r.max()), "corr": float(np.corrcoef(obs_r.ravel(), sum_r.ravel())[0, 1]),
                     "observed_range_pct": [float(obs_r.min()), float(obs_r.max())]},
            "mse": {"median_abs_err_pp": float(np.median(err_d)), "p95_abs_err_pp": float(np.percentile(err_d, 95)),
                    "max_abs_err_pp": float(err_d.max()), "corr": float(np.corrcoef(obs_d.ravel(), sum_d.ravel())[0, 1]),
                    "observed_range_pct": [float(obs_d.min()), float(obs_d.max())]}}

    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"wspace": 0.42})
    for ax, (x, y, k, title) in zip(axes, [(sum_r, obs_r, "rate", "(a) rate"), (sum_d, obs_d, "mse", "(b) MSE")]):
        hi = 1.05 * max(x.max(), y.max())
        lo = min(0.0, x.min(), y.min())
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.6, ls="--", zorder=1)
        ax.scatter(x.ravel(), y.ravel(), s=2.5, color="#2a78d6", alpha=0.35, linewidths=0, zorder=2,
                   rasterized=True)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("sum of blocks (%)")
        if k == "rate":
            ax.set_ylabel("measured (%)")
        s = nums[k]
        ax.text(0.04, 0.96, f"|error| median {s['median_abs_err_pp']:.2f} pp\np95 {s['p95_abs_err_pp']:.2f} pp"
                            f"\nr = {s['corr']:.3f}", transform=ax.transAxes, ha="left", va="top",
                fontsize=5.8, color=INK2)
        ax.grid(True)
        ax.set_axisbelow(True)
    save(fig, out, "fig_additivity")
    return nums


# --------------------------------------------------------------------------- figure 4
def selector_space(main, fact):
    """The 1000 decoder combinations: measured R, D, C and the selector's sum prediction (as in selector_check)."""
    D, R, C = fact["D"], fact["R"], fact["C"]
    n_rates = D.shape[0]
    col = {spec_of(m): i for i, m in enumerate(fact["meta"])}
    f, rf = fact["names"].index("fp32"), main["names"].index("fp32")
    options = [FP32] + sorted({spec_of(m)[BLOCKS.index("g_s")] for m in fact["meta"]} - {FP32}, reverse=True)
    rel_r = {b: {FP32: np.zeros(n_rates)} for b in DEC}
    rel_d = {b: {FP32: np.zeros(n_rates)} for b in DEC}
    for i, m in enumerate(main["meta"]):
        if m["family"] != "one-block" or m["scheme"] != "tf_enhanced":
            continue
        s = spec_of(m)
        for b in DEC:
            p = s[BLOCKS.index(b)]
            if p != FP32:
                rel_r[b][p] = main["R"][:, i] / main["R"][:, rf] - 1
                rel_d[b][p] = main["D"][:, i] / main["D"][:, rf] - 1
    combos = list(itertools.product(options, repeat=len(DEC)))
    cols = np.array([col[(FP32,) + c] for c in combos])
    Rp = R[:, [f]] * (1 + np.stack([sum(rel_r[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1))
    Dp = D[:, [f]] * (1 + np.stack([sum(rel_d[b][p] for b, p in zip(DEC, c)) for c in combos], axis=1))
    n_q = np.array([sum(p != FP32 for p in c) for c in combos])
    uniform = np.array([len(set(c)) == 1 for c in combos])
    return D[:, cols], R[:, cols], C[:, cols], Dp, Rp, D[:, [f]], n_q, uniform


def fig_selector(main, fact, out, max_mse_ratio, step_db):
    Dm, Rm, Cm, Dp, Rp, Dfp, n_q, uniform = selector_space(main, fact)
    lim = max_mse_ratio * Dfp
    adm, adm_pred = (Dm <= lim).all(axis=0), (Dp <= lim).all(axis=0)
    db = np.arange(-60, 40 + 1e-9, step_db)
    lam = gam = 10 ** (db / 10)
    Jt = costs(Dm, Rm, Cm, lam, gam, "curve")
    best = np.where(adm[None, None, :], Jt, np.inf).min(axis=-1)

    def extra(k):
        return 100 * (np.take_along_axis(Jt, k[..., None], -1)[..., 0] / best - 1)

    pick = lambda J, mask: np.argmin(np.where(mask[None, None, :], J, np.inf), axis=-1)  # noqa: E731
    x_sel = extra(pick(costs(Dp, Rp, Cm, lam, gam, "curve"), adm_pred))
    x_uni = extra(pick(Jt, adm & (uniform | (n_q == 0))))
    nums = {}
    for name, x in (("uniform", x_uni), ("selector", x_sel)):
        nums[name] = {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()),
                      "share_within_1pct": float((x <= 1).mean())}

    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True, gridspec_kw={"wspace": 0.16})
    norm = BoundaryNorm(X_EDGES, len(X_RAMP))
    panels = [(x_uni, "(a) best uniform decoder"), (x_sel, "(b) selector, 28 measured")]
    for ax, (x, title) in zip(axes, panels):
        im = ax.imshow(np.clip(x, 0, X_EDGES[-1] - 1e-6).T, origin="lower", aspect="auto", interpolation="nearest",
                       extent=[db[0] - step_db / 2, db[-1] + step_db / 2] * 2, cmap=ListedColormap(X_RAMP), norm=norm)
        axes_db(ax, ylabel=ax is axes[0])
        ax.set_title(title, loc="left", color=INK)
        star(ax, size=7)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", pad=0.24, fraction=0.06, aspect=40, spacing="uniform")
    cb.set_ticks([np.mean(X_EDGES[k:k + 2]) for k in range(len(X_NAMES))])   # class centres
    cb.set_ticklabels(X_NAMES)
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("extra cost over the best of the 1000 measured (%), curve cost", color=INK2, fontsize=6.5)
    cb.outline.set_edgecolor(AXIS)
    save(fig, out, "fig_selector")
    return nums


# --------------------------------------------------------------------------- tables
def block_table(main):
    macs = json.load(open(main["files"][0]))["macs"]
    px = macs["pixels_mean"]
    dec = {b: 0.0 for b in BLOCKS}
    enc = {b: 0.0 for b in BLOCKS}
    for name, v in macs["by_module_decoder"].items():
        dec[block_of(name)] += v / px / 1e3
    for name, v in macs["by_module_encoder"].items():
        enc[block_of(name)] += v / px / 1e3
    return {"decoder_kmac_px": dec, "encoder_kmac_px_recorded": enc,
            "decoder_total": float(sum(dec.values()))}


def bd_table(main, rows_wanted):
    ps = psnr_table(main["files"])
    names, meta, R, C = main["names"], main["meta"], main["R"], main["C"]
    fp = names.index("fp32")
    by_label = {}
    for i, m in enumerate(meta):
        if m.get("scheme") not in (None, "tf_enhanced"):
            continue
        by_label.setdefault(spec_label(m["spec"]), i)
    out = []
    for lab in rows_wanted:
        i = by_label[lab]
        out.append({"label": lab, "family": meta[i]["family"], "kmaceq_px": float(C[0, i]),
                    "times_below_fp32": float(C[0, fp] / C[0, i]),
                    "bd_rate_pct": bd_rate(R[:, fp], ps["fp32"], R[:, i], ps[names[i]]),
                    "rate_change_pct": float(100 * np.mean(R[:, i] / R[:, fp] - 1)),
                    "psnr_change_db": float(np.mean(ps[names[i]] - ps["fp32"]))})
    return out


def signed(x, d):
    """'+1.23', '$-$1.23', or '0.00' when it rounds to zero (no '-0.00')."""
    t = f"{abs(x):.{d}f}"
    if float(t) == 0:
        return t
    return ("+" if x > 0 else "$-$") + t


def num(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.2f}"


def tex_label(lab):
    if " " not in lab and not lab.startswith(("s", "h", "c", "a")):
        return lab
    return r"\cfg{" + lab + "}"


def write_tables(out, blocks, sens, bd, sel):
    rows = []
    order = [("g_a", r"analysis $g_a$"), ("g_s", r"synthesis $g_s$"), ("hyper", "hyperprior"),
             ("context", "context model")]
    for b, name in order:
        s = {r["pair"]: r for r in sens if r["block"] == b}
        dec = blocks["decoder_kmac_px"][b]
        share = f"{100 * dec / blocks['decoder_total']:.1f}" if dec > 0 else "--"
        cells = " & ".join(("0" if s[p]["rate_pct_exact_zero_all_images"] else signed(s[p]["rate_pct"], 2))
                           + " / " + signed(s[p]["mse_pct"], 1) for p in ("W10A12", "W8A10", "W8A8"))
        rows.append(f"{name} & {f'{dec:.1f}' if dec > 0 else '--'} & {share} & {cells} \\\\")
    with open(os.path.join(out, "tab_blocks.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrccc@{}}\n\\toprule\n"
                 " & \\multicolumn{2}{c}{decoder} & \\multicolumn{3}{c}{$\\Delta$rate / $\\Delta$MSE (\\%), block alone}\\\\\n"
                 "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}\n"
                 "block & kMAC/px & \\% & W10A12 & W8A10 & W8A8 \\\\\n\\midrule\n"
                 + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = [f"{tex_label(r['label'])} & {r['kmaceq_px']:.1f} & {r['times_below_fp32']:.1f} & "
            f"{signed(r['rate_change_pct'], 2)} & {signed(r['psnr_change_db'], 2)} & {signed(r['bd_rate_pct'], 2)} \\\\"
            for r in bd]
    with open(os.path.join(out, "tab_bdrate.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
                 "configuration & $C$ & $\\times$ & $\\Delta R$ (\\%) & $\\Delta$PSNR & BD-rate (\\%) \\\\\n\\midrule\n"
                 + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    names = [("selector", "selector (sum of blocks)", 28), ("dominant", "dominant block per axis", 28),
             ("one_block_only", "the 28, not combined", 28), ("random", "27 random + FP32", 28),
             ("uniform", "uniform decoder", 10), ("menus", "greedy menus", 118)]
    rows = []
    for key, name, n in names:
        cells = " & ".join(f"{num(sel['costs'][c][key]['p95'])} / {100 * sel['costs'][c][key]['share_within_1pct']:.0f}"
                           for c in ("curve", "point", "mean"))
        rows.append(f"{name} & {n} & {cells} \\\\")
    with open(os.path.join(out, "tab_selector.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lrccc@{}}\n\\toprule\n"
                 "strategy & meas. & curve & point & mean \\\\\n\\midrule\n"
                 + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print(f"tables -> {out}/tab_{{blocks,bdrate,selector}}.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/rdc/cells_wa/kodak__*.json")
    ap.add_argument("--factorial", default="results/rdc/cells_wa_factorial/kodak__*.json")
    ap.add_argument("--selector_json", default="results/rdc/aimet/selector_check.json",
                    help="Written by selector_check.py; the table of strategies is read from it.")
    ap.add_argument("--out", default="results/rdc/artigo")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0)
    ap.add_argument("--grid", type=int, default=400, help="Grid of the application maps, per axis.")
    ap.add_argument("--step_db", type=float, default=1.0, help="Grid step of the selector figure.")
    args = ap.parse_args()

    style()
    main_ = load(args.main, "dec")
    fact = load(args.factorial, "dec")
    blocks = block_table(main_)
    sens = fig_blocks(main_, args.out)
    maps = fig_maps(main_, args.out, args.max_mse_ratio, args.grid)
    add = fig_additivity(main_, fact, args.out)
    selfig = fig_selector(main_, fact, args.out, args.max_mse_ratio, args.step_db)
    bd = bd_table(main_, ["FP32", "W12A16", "s12/12 h12/12 c12/12", "s10/12 h8/10 c10/12", "s10/12 h8/10 c8/10",
                          maps["curve"]["streaming"]["winner"], "W8A10", "W8A8"])
    sel = json.load(open(args.selector_json))
    write_tables(args.out, blocks, sens, bd, sel)
    for k in ("uniform", "selector"):
        ref = sel["costs"]["curve"][k]["p95"]
        if abs(ref - selfig[k]["p95"]) > 1e-6:
            raise SystemExit(f"figure 4 does not reproduce selector_check.py ({k}: {selfig[k]['p95']} vs {ref})")

    numbers = {"main_cells": args.main, "factorial_cells": args.factorial, "rate_points": main_["rates"],
               "max_mse_ratio": args.max_mse_ratio, "fp32": {"bpp": (main_["R"][:, main_["names"].index("fp32")]
                                                                     / (1920 * 1080 * 30 / 1e6)).tolist()},
               "blocks": blocks, "one_block": sens, "maps": maps, "additivity": add,
               "selector_figure_curve": selfig, "bd_rate": bd, "selector_table_from": args.selector_json}
    with open(os.path.join(args.out, "paper_numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=1)
    print(f"numbers -> {os.path.join(args.out, 'paper_numbers.json')}")


if __name__ == "__main__":
    main()
