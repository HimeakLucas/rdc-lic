"""Application-space map of the quantization configurations of one codec.

Reads the cells written by aimet/sweep_wa.py. Every configuration was measured at the
same rate points. An application is a pair (lambda, gamma) of weights in
J = D + lambda R + gamma C, and the map paints each application with the
configuration of lowest cost. Two costs are available:

    curve  the configuration is a curve over its rate points, scored by the curve
           cost of the ICIP 2026 paper (Eqs. 7-9): the length-weighted mean distance
           of the curve to the plane D + lambda R + gamma C = 0
    point  every (configuration, rate point) is a candidate point with its own J, and
           the configuration that owns the cheapest point wins

Units follow the paper, so the map can be read against its Fig. 7:
    D  MSE on 8-bit RGB
    R  Mb/s of a 1920x1080, 30 Hz sequence coded frame by frame  (= bpp x 62.208)
    C  kMAC-equivalent per pixel: bit operations / (32 x 32) / 1000, so the fp32
       codec sits at its plain kMAC/pixel
    lambda, gamma in dB = 10 log10 of the linear weights

A configuration is a precision assignment (the spec); the same spec calibrated under
different schemes is one configuration, represented at each application by whichever
scheme costs least there.

Admissibility: with a large enough lambda or gamma the cheapest point wins whatever its
distortion, so a candidate set with broken codecs in it hands them whole corners of the
plane. --max_mse_ratio keeps only configurations whose MSE stays within that factor of
the fp32 MSE at every rate point; 0 disables the filter.

Dominance check: a configuration is pointwise dominated when another admissible one is
no worse in rate, distortion and complexity at every rate point and better somewhere.
No application can prefer it point by point, yet the curve cost can still rank it first
(it weights segments by length, so stretching the cheap end of a curve lowers the mean).
The share of the plane such configurations win is reported.

    python scripts/rdc/application_map.py --cells "results/rdc/cells_wa/kodak__*.json"
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_cost import curve_cost_row  # noqa: E402

MBPS_PER_BPP = 1920 * 1080 * 30 / 1e6
BLOCKS = ["g_a", "g_s", "hyper", "context"]
BLOCK_LETTER = {"g_a": "a", "g_s": "s", "hyper": "h", "context": "c"}
STREAMING = (7.02, 1.14)            # (lambda, gamma) of the paper's streaming application, linear

# categorical slots in their fixed order, chart surface and ink
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def colour(k):
    """Series colour k; past the eight of the palette, cycle through tab20 (only with a large --top)."""
    if k < len(SERIES):
        return SERIES[k]
    import matplotlib
    return matplotlib.colors.to_hex(matplotlib.colormaps["tab20"]((k - len(SERIES)) % 20))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
OTHER = "#c3c2b7"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
C_TICKS = [10, 20, 50, 100, 200, 500, 1000]
LEGEND_NOTE = ("WnAm: codec inteiro a n bits de peso e m de ativação\n"
               "a, s, h, c: g_a, g_s, hiper, contexto em W/A bits;\n"
               "bloco omitido fica em FP32")


def pair_tag(wa):
    return "FP32" if tuple(wa) == (32, 32) else f"W{wa[0]}A{wa[1]}"


def spec_label(spec):
    """'W8A8' for a uniform spec; otherwise one 'letter W/A' per quantized block."""
    pairs = [tuple(spec[b]) for b in BLOCKS]
    if len(set(pairs)) == 1:
        return pair_tag(pairs[0])
    return " ".join(f"{BLOCK_LETTER[b]}{spec[b][0]}/{spec[b][1]}" for b in BLOCKS if tuple(spec[b]) != (32, 32))


def load(pattern, complexity):
    files = sorted(glob.glob(pattern))
    if len(files) < 2:
        raise SystemExit(f"need at least two rate points, found {len(files)} for {pattern}")
    cells = [json.load(open(f)) for f in files]
    tables = [{p["name"]: p for p in c["points"]} for c in cells]
    # curve order = increasing rate of the fp32 point
    order = np.argsort([t["fp32"]["bpp"] for t in tables])
    cells, tables = [cells[i] for i in order], [tables[i] for i in order]
    names = sorted(set.intersection(*[set(t) for t in tables]))
    dropped = len(set.union(*[set(t) for t in tables])) - len(names)
    D = np.array([[t[n]["mse"] for n in names] for t in tables])
    R = np.array([[t[n]["bpp"] for n in names] for t in tables]) * MBPS_PER_BPP
    key = {"dec": ("kmaceq_px_dec",), "total": ("kmaceq_px_dec", "kmaceq_px_enc")}[complexity]
    C = np.array([[sum(t[n][k] for k in key) for n in names] for t in tables])
    meta = [tables[0][n] for n in names]
    return {"files": [files[i] for i in order], "rates": [c["rate_point"] for c in cells],
            "corpus": cells[0]["corpus"], "names": names, "meta": meta, "D": D, "R": R, "C": C,
            "dropped_incomplete": dropped}


def cost_row(D, R, C, l, gam, cost):
    """Cost of every configuration at one lambda, for every gamma: (len(gam), n_configurations).

    Both costs are expressed as distances to the cost plane, so their surfaces compare.
    For `point` the second value is the index of the rate point that achieves it.
    """
    if cost == "curve":
        return curve_cost_row(D, R, C, l, gam), None
    s = D[None, :, :] + l * R[None, :, :] + gam[:, None, None] * C[None, :, :]
    s = s / np.sqrt(1.0 + l * l + gam ** 2)[:, None, None]
    return s.min(axis=1), s.argmin(axis=1)


def winners_map(D, R, C, lam, gam, cost="curve", keep_cost_of=()):
    """argmin of the cost over the plane, the rate point used (point cost), and a few cost surfaces."""
    W = np.empty((len(lam), len(gam)), dtype=np.int32)
    used = np.full((len(lam), len(gam)), -1, dtype=np.int32)
    kept = {i: np.empty((len(lam), len(gam))) for i in keep_cost_of}
    rows = np.arange(len(gam))
    for a, l in enumerate(lam):
        J, rate_idx = cost_row(D, R, C, l, gam, cost)
        W[a] = np.argmin(J, axis=1)
        if rate_idx is not None:
            used[a] = rate_idx[rows, W[a]]
        for i in kept:
            kept[i][a] = J[:, i]
    return W, used, kept


def pointwise_dominated(D, R, C, idx):
    """For each configuration in idx: is another one in idx no worse at every rate point and better somewhere?"""
    out = {}
    for i in idx:
        for j in idx:
            if i == j:
                continue
            le = (R[:, j] <= R[:, i]).all() and (D[:, j] <= D[:, i]).all() and (C[:, j] <= C[:, i]).all()
            lt = (R[:, j] < R[:, i]).any() or (D[:, j] < D[:, i]).any() or (C[:, j] < C[:, i]).any()
            if le and lt:
                out[int(i)] = int(j)
                break
    return out


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": False,
    })


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {path}")


def named_slots(order, share, top):
    """Winners that get their own colour, in order of increasing complexity."""
    by_share = sorted(order, key=lambda s: -share[s])
    named = set(by_share[:top] if len(order) <= top else by_share[:top - 1])
    return [s for s in order if s in named]


def fig_map(W_spec, specs, order, share, C_of, lam_db, gam_db, title, path, top=8, star=True):
    """Winner map. `order` lists winning spec ids by increasing complexity."""
    slots = named_slots(order, share, top)
    palette = [colour(k) for k in range(len(slots))] + [OTHER]
    remap = np.full(W_spec.shape, len(slots), dtype=np.int32)
    for k, s in enumerate(slots):
        remap[W_spec == s] = k

    fig, ax = plt.subplots(figsize=(6.9, 4.2))
    ax.imshow(remap.T, origin="lower", aspect="auto", interpolation="nearest",
              extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]],
              cmap=ListedColormap(palette), vmin=-0.5, vmax=len(palette) - 0.5)
    ax.set_xlabel(r"$\lambda$ (dB)")
    ax.set_ylabel(r"$\gamma$ (dB)")
    ax.set_title(title, loc="left", color=INK)

    # direct labels on the regions large enough to hold them
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    for k, s in enumerate(slots):
        mask = W_spec == s
        if share[s] < 0.04:
            continue
        ci, cj = int(round(np.mean(np.nonzero(mask)[0]))), int(round(np.mean(np.nonzero(mask)[1])))
        if not mask[ci, cj]:
            continue
        ax.text(L[ci, cj], G[ci, cj], spec_label(specs[s]), ha="center", va="center", fontsize=7,
                color=INK if colour(k) == "#eda100" else "#ffffff", fontweight="bold")

    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=colour(k),
                          label=f"{spec_label(specs[s])}  ({C_of[s]:.0f})")
               for k, s in enumerate(slots)]
    rest = [s for s in order if s not in slots]
    if rest:
        handles.append(plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=OTHER,
                                  label=f"outras {len(rest)} ({100*sum(share[s] for s in rest):.0f}% do plano)"))
    if star:
        sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
        ax.plot([sx], [sy], marker="*", markersize=11, color=INK, markeredgecolor="#ffffff",
                markeredgewidth=0.8, linestyle="")
        ia, ig = np.argmin(abs(lam_db - sx)), np.argmin(abs(gam_db - sy))
        s_star = int(W_spec[ia, ig])
        handles.append(plt.Line2D([], [], marker="*", linestyle="", markersize=9, color=INK,
                                  label=f"Streaming (artigo): {spec_label(specs[s_star])}  ({C_of[s_star]:.0f})"))
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                    title="Melhor configuração (kMAC-eq/px)", alignment="left",
                    ncol=1 if len(handles) <= 14 else 2, fontsize=None if len(handles) <= 14 else 5.5)
    leg.get_title().set_fontsize(7.5)
    leg.get_title().set_color(INK2)
    ax.text(1.035, 0.0, LEGEND_NOTE, transform=ax.transAxes, fontsize=6.3, color=MUTED, va="bottom", ha="left")
    save(fig, path)


def fig_projections(data, adm, spec_id, slots, specs, path):
    """The cloud as three projections; every configuration is a curve over the rate points."""
    D, R, C, meta = data["D"], data["R"], data["C"], data["meta"]
    fam_colour = {"uniform": SERIES[0], "mixed": SERIES[1], "one-block": SERIES[2]}
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    fig.subplots_adjust(wspace=0.3)
    panels = [(R, D, "Taxa (Mb/s)", "Distorção (MSE)"), (C, D, "Complexidade (kMAC-eq/px)", "Distorção (MSE)"),
              (R, C, "Taxa (Mb/s)", "Complexidade (kMAC-eq/px)")]
    winner_of = {s: k for k, s in enumerate(slots)}
    fp = data["names"].index("fp32")
    for ax, (X, Y, xl, yl) in zip(axes, panels):
        for i in np.nonzero(adm)[0]:
            fam = meta[i]["family"]
            if fam == "fp32" or spec_id[i] in winner_of:
                continue
            ax.plot(X[:, i], Y[:, i], color=fam_colour[fam], lw=0.7, alpha=0.30, marker="o", ms=1.6,
                    zorder=1)
        drawn = set()
        for i in np.nonzero(adm)[0]:
            s = spec_id[i]
            if s in winner_of and s not in drawn and meta[i]["family"] != "fp32":
                # one curve per winning spec: its lowest-distortion scheme
                same = [j for j in np.nonzero(adm)[0] if spec_id[j] == s]
                j = min(same, key=lambda j_: D[:, j_].mean())
                ax.plot(X[:, j], Y[:, j], color=colour(winner_of[s]), lw=2.0, marker="o", ms=4.5,
                        markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=3)
                drawn.add(s)
        ax.plot(X[:, fp], Y[:, fp], color=INK, lw=2.0, marker="o", ms=4.5, markeredgecolor=SURFACE,
                markeredgewidth=0.9, zorder=4)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for axis, is_c in ((ax.xaxis, X is C), (ax.yaxis, Y is C)):
            if is_c:
                (ax.set_xscale if axis is ax.xaxis else ax.set_yscale)("log")
                axis.set_major_locator(FixedLocator(C_TICKS))
                axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
                axis.set_minor_formatter(NullFormatter())
    handles = [plt.Line2D([], [], color=INK, lw=2.0, marker="o", ms=4.5, label="FP32")]
    handles += [plt.Line2D([], [], color=colour(k), lw=2.0, marker="o", ms=4.5, label=spec_label(specs[s]))
                for k, s in enumerate(slots) if spec_label(specs[s]) != "FP32"]
    present = {meta[i]["family"] for i in np.nonzero(adm)[0]}
    names = {"uniform": "Uniforme $W_nA_m$", "mixed": "Mista por bloco", "one-block": "Um bloco quantizado"}
    handles += [plt.Line2D([], [], color=fam_colour[f], lw=0.9, alpha=0.6, marker="o", ms=2, label=names[f])
                for f in ("uniform", "one-block", "mixed") if f in present]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=min(len(handles), 6),
               frameon=False)
    save(fig, path)


def fig_block_bits(W_point, meta, lam_db, gam_db, path):
    """What the winner looks like inside: bits of each decoder-side block, over the plane.

    With a fine candidate set the winner changes every few dB and no legend can name them
    all, but each block only takes a handful of bit-widths. One panel per (block, weight
    or activation) with one shared ordinal scale reads where each block gives way.
    """
    blocks = [("g_s", "$g_s$ (síntese)"), ("context", "contexto"), ("hyper", "hiper")]
    levels = [4, 6, 8, 10, 12, 16, 32]
    ramp = ["#eef5fe", "#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#104281", "#0b0b0b"]   # few bits = light, fp32 = ink
    table = np.array([[[m["spec"][b][k] for m in meta] for k in (0, 1)] for b, _ in blocks])
    present = set(np.unique(table[:, :, np.unique(W_point)]).tolist())
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.14, hspace=0.16)
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    for col, (_b, title) in enumerate(blocks):
        for row, kind in enumerate(("pesos", "ativações")):
            ax = axes[row, col]
            bits = table[col, row][W_point]
            idx = np.searchsorted(levels, bits)
            ax.imshow(idx.T, origin="lower", aspect="auto", interpolation="nearest",
                      extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]],
                      cmap=ListedColormap(ramp), vmin=-0.5, vmax=len(levels) - 0.5)
            for k, b in enumerate(levels):
                mask = idx == k
                if mask.mean() < 0.05:
                    continue
                ci, cj = int(round(np.mean(np.nonzero(mask)[0]))), int(round(np.mean(np.nonzero(mask)[1])))
                if mask[ci, cj]:
                    ax.text(L[ci, cj], G[ci, cj], "FP32" if b == 32 else str(b), ha="center", va="center",
                            fontsize=7.5, fontweight="bold", color=INK if k < 4 else "#ffffff")
            ax.plot([10 * np.log10(STREAMING[0])], [10 * np.log10(STREAMING[1])], marker="*", markersize=9,
                    color=INK, markeredgecolor="#ffffff", markeredgewidth=0.8, linestyle="")
            ax.set_title(f"{title} — bits de {kind}", loc="left", color=INK, fontsize=8)
            if row == 1:
                ax.set_xlabel(r"$\lambda$ (dB)")
            if col == 0:
                ax.set_ylabel(r"$\gamma$ (dB)")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=c, markeredgecolor=AXIS,
                          markeredgewidth=0.5, label="FP32" if b == 32 else f"{b} bits")
               for b, c in zip(levels, ramp) if b in present]
    handles.append(plt.Line2D([], [], marker="*", linestyle="", markersize=9, color=INK, label="Streaming (artigo)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=len(handles), frameon=False)
    save(fig, path)


SEQ_RAMP = ["#e6f0fd", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0b2f5e"]   # light = cheap


def pt(x, d=1):
    """Number with a decimal comma, for the Portuguese labels."""
    return f"{x:.{d}f}".replace(".", ",")


def _main_piece(mask):
    """Largest 4-connected piece of a region."""
    from scipy.ndimage import label
    lab, n = label(mask)
    if n <= 1:
        return mask
    return lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))


def _label_region(ax, mask, lam_db, gam_db, text, color, fontsize=6.8, min_depth=5, keep_clear=6.0, rotation=0):
    """Write `text` at the point of the region farthest from its border, only if it fits inside.

    The streaming star and `keep_clear` dB around it are kept free of labels.
    """
    from scipy.ndimage import distance_transform_edt
    mask = _main_piece(mask)
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    depth[np.hypot(L - sx, G - sy) < keep_clear] = 0
    i, j = np.unravel_index(int(np.argmax(depth)), depth.shape)
    if depth[i, j] < min_depth:
        return False
    t = ax.text(lam_db[i], gam_db[j], text, ha="center", va="center", fontsize=fontsize, color=color,
                fontweight="bold", linespacing=1.05, rotation=rotation)
    bb = t.get_window_extent(ax.figure.canvas.get_renderer()).expanded(1.12, 1.18)
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    ia, ig = (lam_db >= x0) & (lam_db <= x1), (gam_db >= y0) & (gam_db <= y1)
    inside = x0 >= lam_db[0] and x1 <= lam_db[-1] and y0 >= gam_db[0] and y1 <= gam_db[-1]
    star_free = not (x0 <= sx <= x1 and y0 <= sy <= y1)
    if not (inside and star_free and ia.any() and ig.any() and mask[np.ix_(ia, ig)].all()):
        t.remove()
        return False
    return True


def _axes_words(ax):
    ax.set_xlabel(r"$\lambda$ (dB)   peso da taxa $\rightarrow$")
    ax.set_ylabel(r"$\gamma$ (dB)   peso da complexidade $\rightarrow$")


C_CLASSES = [15, 20, 25, 30, 40, 60, 100, 350]                       # kMAC-eq/px class edges
C_CLASS_NAMES = ["< 20", "20–25", "25–30", "30–40", "40–60", "60–100", "> 100 (FP32 = 342)"]
C_CLASS_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def fig_map_complexity(W_spec, specs, C_of, lam_db, gam_db, title, subtitle, path, dominated=None, star_label="",
                       fp32_label="342"):
    """Winner map coloured by the winner's complexity, with the region borders and the names that fit.

    With dozens of winners no categorical palette can name them all. The winner's complexity is
    continuous and reads at a glance, the borders keep every region visible, and a name is
    written only inside a region that can hold it, one block per line.
    """
    from matplotlib.colors import BoundaryNorm
    lut = np.zeros(int(W_spec.max()) + 1)
    for s, c in C_of.items():
        lut[s] = c
    norm = BoundaryNorm(C_CLASSES, len(C_CLASS_RAMP))
    cmap = ListedColormap(C_CLASS_RAMP)
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    im = ax.imshow(lut[W_spec].T, origin="lower", aspect="auto", interpolation="nearest",
                   extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], cmap=cmap, norm=norm)
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    wins = sorted(np.unique(W_spec), key=lambda s: -(W_spec == s).sum())
    for s in wins:
        ax.contour(L, G, (W_spec == s).astype(float), levels=[0.5], colors=[SURFACE], linewidths=0.6)
    named = 0
    for s in wins:
        text = spec_label(specs[s]).replace(" ", "\n")
        colour_ = "#ffffff" if int(norm(C_of[s])) >= 3 else INK
        named += _label_region(ax, W_spec == s, lam_db, gam_db, text, colour_)
    if dominated is not None and dominated.any():
        with plt.rc_context({"hatch.linewidth": 0.45, "hatch.color": SURFACE}):
            ax.contourf(L, G, dominated.astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
        for coll in ax.collections[-1:]:
            coll.set_edgecolor(SURFACE)
            coll.set_linewidth(0)
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ax.plot([sx], [sy], marker="*", markersize=13, color=INK, markeredgecolor="#ffffff", markeredgewidth=1.0,
            linestyle="", zorder=5)
    if star_label:
        ax.annotate(star_label, xy=(sx, sy), xytext=(sx + 7, sy + 9), fontsize=7, color=INK, fontweight="bold",
                    ha="left", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=AXIS, lw=0.6),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=0, shrinkB=6))
    _axes_words(ax)
    ax.set_title(title, loc="left", color=INK, pad=22)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.2, color=INK2, va="bottom")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045, spacing="uniform")
    cb.set_ticks([np.sqrt(C_CLASSES[k] * C_CLASSES[k + 1]) for k in range(len(C_CLASS_NAMES))])
    cb.set_ticklabels(C_CLASS_NAMES[:-1] + [C_CLASS_NAMES[-1].replace("342", fp32_label)])
    cb.minorticks_off()
    cb.set_label("complexidade da vencedora (kMAC-eq/px)", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    note = (f"{len(wins)} regiões; {named} com nome. Rótulo: um bloco por linha (s = síntese, h = hiper, "
            "c = contexto, a = análise; pesos/ativações em bits); bloco omitido fica em FP32.")
    if dominated is not None and dominated.any():
        note += f"\nHachurado: vencedora pior que o FP32 em todos os níveis ({pt(100 * dominated.mean(), 1)}% do plano)."
    ax.text(0, -0.17, note, transform=ax.transAxes, fontsize=6.4, color=MUTED, va="top", linespacing=1.4)
    save(fig, path)
    return named


def fig_map_numbered(W_spec, specs, C_of, rows, lam_db, gam_db, title, path, zoom=(-25.0, 20.0, -28.0, 10.0),
                     dominated=None):
    """Every winner identified without a legend of colours: numbered regions, a zoom, a key.

    Regions are numbered by increasing complexity and coloured by complexity class. The thin
    regions crowd around the centre of the plane, so a second panel enlarges that window; a
    region too thin for its number in either panel is flagged in the key.
    """
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Rectangle
    by_label = {r["label"]: r for r in rows}
    order = sorted(np.unique(W_spec), key=lambda s: (C_of[s], -(W_spec == s).sum()))
    number = {s: k + 1 for k, s in enumerate(order)}
    lut = np.zeros(int(W_spec.max()) + 1)
    for s_, c in C_of.items():
        lut[s_] = c
    norm = BoundaryNorm(C_CLASSES, len(C_CLASS_RAMP))
    cmap = ListedColormap(C_CLASS_RAMP)
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ia, ig = np.argmin(abs(lam_db - sx)), np.argmin(abs(gam_db - sy))
    s_star = int(W_spec[ia, ig])

    fig = plt.figure(figsize=(13.6, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.12, left=0.05, right=0.99, top=0.86, bottom=0.11)
    ax_full, ax_zoom, ax_key = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    labelled = set()
    for ax, window in ((ax_full, None), (ax_zoom, zoom)):
        ax.imshow(lut[W_spec].T, origin="lower", aspect="auto", interpolation="nearest",
                  extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], cmap=cmap, norm=norm)
        for s in order:
            ax.contour(L, G, (W_spec == s).astype(float), levels=[0.5], colors=[SURFACE], linewidths=0.6)
        if dominated is not None and dominated.any():
            with plt.rc_context({"hatch.linewidth": 0.45, "hatch.color": SURFACE}):
                ax.contourf(L, G, dominated.astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
        if window is not None:
            ax.set_xlim(window[0], window[1])
            ax.set_ylim(window[2], window[3])
            inside = (L >= window[0]) & (L <= window[1]) & (G >= window[2]) & (G <= window[3])
        else:
            inside = np.ones(W_spec.shape, bool)
        for s in order:
            mask = (W_spec == s) & inside
            if not mask.any():
                continue
            colour_ = "#ffffff" if int(norm(C_of[s])) >= 3 else INK
            fs = 7.5 if window is None else 8.5
            clear = 2.5 if window is not None else 4.0
            # full size first, then smaller, then turned for tall thin strips
            for size, turn in ((fs, 0), (fs - 1.5, 0), (fs - 1.5, 90)):
                if _label_region(ax, mask, lam_db, gam_db, str(number[s]), colour_, fontsize=size, min_depth=1.5,
                                 keep_clear=clear, rotation=turn):
                    labelled.add(s)
                    break
        ax.plot([sx], [sy], marker="*", markersize=14, color=INK, markeredgecolor="#ffffff", markeredgewidth=1.0,
                linestyle="", zorder=5)
        _axes_words(ax)
    ax_full.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False,
                                edgecolor=INK, lw=1.0, ls="-", zorder=6))
    ax_full.set_title("plano inteiro (o retângulo é ampliado ao lado)", loc="left", color=INK2, fontsize=8)
    ax_zoom.set_title(f"centro do plano: λ {pt(zoom[0], 0)} a {pt(zoom[1], 0)} dB, γ {pt(zoom[2], 0)} a "
                      f"{pt(zoom[3], 0)} dB", loc="left", color=INK2, fontsize=8)
    ax_zoom.set_ylabel("")
    for side in ("top", "right", "bottom", "left"):
        ax_zoom.spines[side].set_color(INK)

    # the key: one line per winner, by increasing complexity
    ax_key.axis("off")
    head = f"{'nº':>3}  {'configuração':<22}{'kMAC-eq/px':>10}{'taxa':>8}{'PSNR':>8}{'plano':>7}"
    ax_key.text(0, 1.0, head, transform=ax_key.transAxes, family="monospace", fontsize=6.6, color=INK2,
                va="top", fontweight="bold")
    step = 0.97 / (len(order) + 1)
    for k, s in enumerate(order):
        r = by_label[spec_label(specs[s])]
        rate = r["mean_rate_change_pct_vs_fp32"]
        line = (f"{number[s]:>3}  {spec_label(specs[s]):<22}{pt(C_of[s]):>10}{('+' if rate >= 0 else '') + pt(rate, 2) + '%':>8}"
                f"{pt(r['mean_psnr_change_db_vs_fp32'], 2):>8}{pt(100 * r['plane_share'], 1) + '%':>7}")
        flags = (" ★ streaming" if s == s_star else "") + ("" if s in labelled else " (fina demais)")
        y = 1.0 - (k + 1.3) * step
        ax_key.text(0, y, line + flags, transform=ax_key.transAxes, family="monospace", fontsize=6.6,
                    color=INK, va="top", fontweight="bold" if s == s_star else "normal")
        ax_key.add_patch(Rectangle((-0.035, y - 0.75 * step), 0.025, 0.7 * step, transform=ax_key.transAxes,
                                   facecolor=cmap(int(norm(C_of[s]))), edgecolor=AXIS, lw=0.4, clip_on=False))
    note = ("taxa e PSNR: média dos 5 níveis contra o FP32. Rótulo: s = síntese, h = hiper, c = contexto, a = análise, "
            "pesos/ativações em bits; bloco omitido fica em FP32. Cor = faixa de complexidade.")
    if dominated is not None and dominated.any():
        note += " Hachurado: vencedora pior que o FP32 em todos os níveis."
    fig.text(0.05, 0.02, note, fontsize=6.6, color=MUTED, va="bottom")
    fig.text(0.05, 0.955, title, fontsize=10, color=INK, va="bottom")
    fig.text(0.05, 0.915, f"{len(order)} vencedoras numeradas por complexidade crescente; ★ = streaming do artigo "
                          f"(nº {number[s_star]}, {spec_label(specs[s_star])})", fontsize=7.6, color=INK2, va="bottom")
    save(fig, path)
    return len(labelled), len(order)


def fig_block_pairs(W_point, meta, lam_db, gam_db, path):
    """One panel per decoder block: the (weight, activation) pair the winner gives it, by name."""
    from matplotlib.colors import LogNorm
    blocks = [("g_s", "síntese ($g_s$)"), ("context", "contexto"), ("hyper", "hiper")]
    norm = LogNorm(36, 1024)
    cmap = LinearSegmentedColormap.from_list("bseq", SEQ_RAMP)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    L, G = np.meshgrid(lam_db, gam_db, indexing="ij")
    w = np.array([[m["spec"][b][0] for m in meta] for b, _ in blocks])
    a = np.array([[m["spec"][b][1] for m in meta] for b, _ in blocks])
    for k, (ax, (_b, title)) in enumerate(zip(axes, blocks)):
        W, A = w[k][W_point], a[k][W_point]
        pair = W * 100 + A
        im = ax.imshow((W * A).T, origin="lower", aspect="auto", interpolation="nearest",
                       extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], cmap=cmap, norm=norm)
        for p in np.unique(pair):
            mask = pair == p
            ax.contour(L, G, mask.astype(float), levels=[0.5], colors=[SURFACE], linewidths=0.6)
            wp, ap_ = divmod(int(p), 100)
            text = "FP32" if wp == 32 and ap_ == 32 else f"{wp}/{ap_}"
            _label_region(ax, mask, lam_db, gam_db, text, "#ffffff" if norm(wp * ap_) > 0.55 else INK,
                          fontsize=7.5, min_depth=4)
        ax.plot([10 * np.log10(STREAMING[0])], [10 * np.log10(STREAMING[1])], marker="*", markersize=10,
                color=INK, markeredgecolor="#ffffff", markeredgewidth=0.8, linestyle="", zorder=5)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(r"$\lambda$ (dB)   peso da taxa $\rightarrow$")
    axes[0].set_ylabel(r"$\gamma$ (dB)   peso da complexidade $\rightarrow$")
    cb = fig.colorbar(im, ax=axes, pad=0.01, fraction=0.025)
    ticks = [48, 80, 120, 192, 1024]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["6×8", "8×10", "10×12", "12×16", "FP32"])
    cb.minorticks_off()
    cb.set_label("bits de peso × bits de ativação", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.text(0.125, 0.99, "O que a vencedora faz em cada bloco: pesos/ativações (bits); ★ = streaming do artigo",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, path)


def near_ties(D, R, C, idx, spec_id, lam, gam, cost, tol=0.01):
    """At each application, how many configurations cost at most (1 + tol) x the best."""
    sid = spec_id[idx]
    uniq, inv = np.unique(sid, return_inverse=True)
    onehot = np.zeros((len(idx), len(uniq)))
    onehot[np.arange(len(idx)), inv] = 1
    out = np.empty((len(lam), len(gam)), dtype=int)
    for a, l in enumerate(lam):
        J = cost_row(D[:, idx], R[:, idx], C[:, idx], l, gam, cost)[0]
        near = (J <= (1 + tol) * J.min(axis=1, keepdims=True)).astype(float)
        out[a] = ((near @ onehot) > 0).sum(axis=1)
    return out


def fig_ties(ties, lam_db, gam_db, title, subtitle, path):
    """Where the name of the winner is a matter of ties: configurations within 1% of the best."""
    from matplotlib.colors import BoundaryNorm
    bounds = [0.5, 1.5, 2.5, 5.5, 10.5, 20.5, max(21.5, ties.max() + 0.5)]
    names = ["1", "2", "3–5", "6–10", "11–20", f"21–{ties.max()}" if ties.max() > 21 else "21"]
    cmap = ListedColormap(SEQ_RAMP[1:7])
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    im = ax.imshow(ties.T, origin="lower", aspect="auto", interpolation="nearest",
                   extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]], cmap=cmap, norm=BoundaryNorm(bounds, 6))
    ax.plot([10 * np.log10(STREAMING[0])], [10 * np.log10(STREAMING[1])], marker="*", markersize=13, color=INK,
            markeredgecolor="#ffffff", markeredgewidth=1.0, linestyle="", zorder=5)
    _axes_words(ax)
    ax.set_title(title, loc="left", color=INK, pad=22)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.2, color=INK2, va="bottom")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045, ticks=[(bounds[k] + bounds[k + 1]) / 2 for k in range(6)])
    cb.set_ticklabels(names)
    cb.set_label("configurações a até 1% do melhor custo", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    save(fig, path)


def fig_cost(J, lam_db, gam_db, label, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.7))
    im = ax.imshow(10 * np.log10(J).T, origin="lower", aspect="auto",
                   extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]],
                   cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff"] + BLUE_RAMP))
    ax.set_xlabel(r"$\lambda$ (dB)")
    ax.set_ylabel(r"$\gamma$ (dB)")
    ax.set_title(f"Custo J — {label}", loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label(r"$10\,\log_{10} J$", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/rdc/cells_wa/kodak__*.json")
    ap.add_argument("--out_dir", default="results/rdc/mapa_wa")
    ap.add_argument("--tag", default="", help="Suffix for the output files.")
    ap.add_argument("--cost", choices=("curve", "point"), default="curve",
                    help="Curve cost of the paper (Eqs. 7-9), or every (configuration, rate point) as a point.")
    ap.add_argument("--complexity", choices=("dec", "total"), default="dec",
                    help="Decoder-side bit operations (the paper's convention) or encoder + decoder.")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0,
                    help="Admissible if MSE <= ratio x fp32 MSE at every rate point; 0 keeps everything.")
    ap.add_argument("--lam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--gam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--grid", type=int, default=400)
    ap.add_argument("--top", type=int, default=8, help="Winners named in the legend; the rest share one grey.")
    ap.add_argument("--families", default="", help="Keep only these families (comma list); fp32 always stays.")
    ap.add_argument("--labels", default="",
                    help="Keep only these configurations, by legend label ('FP32;W16A16;s8/10 h8/10 c8/10'); "
                         "every calibration scheme of a kept configuration stays.")
    args = ap.parse_args()

    data = load(args.cells, args.complexity)
    D, R, C, names, meta = data["D"], data["R"], data["C"], data["names"], data["meta"]
    fp = names.index("fp32")
    adm = np.ones(len(names), dtype=bool)
    if args.max_mse_ratio > 0:
        adm = (D <= args.max_mse_ratio * D[:, [fp]]).all(axis=0)
    if args.families:
        keep = set(args.families.split(",")) | {"fp32"}
        adm &= np.array([m["family"] in keep for m in meta])
    if args.labels:
        wanted = {s.strip() for s in args.labels.split(";")}
        labels = [spec_label(m["spec"]) for m in meta]
        missing = wanted - set(labels)
        if missing:
            raise SystemExit(f"no configuration with label(s) {sorted(missing)}")
        adm &= np.array([lb in wanted for lb in labels])
        if "FP32" not in wanted:
            raise SystemExit("--labels must include FP32 (the reference)")

    # one configuration per spec; schemes are alternatives inside it
    spec_key = [tuple(tuple(m["spec"][b]) for b in BLOCKS) for m in meta]
    uniq = sorted(set(spec_key))
    spec_id = np.array([uniq.index(k) for k in spec_key])
    specs = [dict(zip(BLOCKS, k)) for k in uniq]
    n_spec_adm = len({spec_id[i] for i in np.nonzero(adm)[0]})
    print(f"{data['corpus']}: {len(data['rates'])} rate points {data['rates']}; {len(names)} measured points, "
          f"{len(uniq)} configurations (specs); admissible: {int(adm.sum())} points, {n_spec_adm} configurations"
          + (f"; {data['dropped_incomplete']} points missing at some rate were dropped" if data["dropped_incomplete"] else ""))

    lam_db = np.linspace(*args.lam_db, args.grid)
    gam_db = np.linspace(*args.gam_db, args.grid)
    lam, gam = 10 ** (lam_db / 10), 10 ** (gam_db / 10)
    idx = np.nonzero(adm)[0]
    fp_local = int(np.nonzero(idx == fp)[0][0])
    W_local, used, kept = winners_map(D[:, idx], R[:, idx], C[:, idx], lam, gam, args.cost, keep_cost_of=[fp_local])
    W_point = idx[W_local]
    W_spec = spec_id[W_point]

    win, counts = np.unique(W_spec, return_counts=True)
    share = {int(s): c / W_spec.size for s, c in zip(win, counts)}
    C_of = {int(s): float(C[0, np.nonzero(spec_id == s)[0][0]]) for s in win}
    order = sorted(share, key=lambda s: (C_of[s], -share[s]))

    # which measured point (scheme) represents each winning spec, by area
    rep = {}
    for s in order:
        p, c = np.unique(W_point[W_spec == s], return_counts=True)
        rep[s] = {names[i]: float(k / W_spec.size) for i, k in zip(p, c)}

    dominated = pointwise_dominated(D, R, C, idx)
    dom_share = float(np.isin(W_point, list(dominated)).mean())

    ia, ig = np.argmin(abs(lam - STREAMING[0])), np.argmin(abs(gam - STREAMING[1]))
    print(f"cost: {args.cost}; {len(order)} of {n_spec_adm} admissible configurations ever win\n")
    print(f"  {'share':>6}  {'C':>7}  {'dR%':>7}  {'dPSNR':>7}  configuration")
    rows = []
    for s in order:
        best = max(rep[s], key=rep[s].get)
        i = names.index(best)
        d_rate = 100 * (R[:, i] / R[:, fp] - 1)
        d_psnr = 10 * np.log10(D[:, fp] / D[:, i])
        dom = [names[dominated[names.index(n)]] for n in rep[s] if names.index(n) in dominated]
        rates_used = sorted({data["rates"][r] for r in np.unique(used[W_spec == s]) if r >= 0})
        print(f"  {100*share[s]:5.1f}%  {C_of[s]:7.1f}  {d_rate.mean():+7.2f}  {d_psnr.mean():+7.3f}  "
              f"{spec_label(specs[s])}   [{best}]" + (f"  DOMINATED by {dom[0]}" if dom else "")
              + (f"  rate points {[r[:3] for r in rates_used]}" if rates_used else ""))
        rows.append({"label": spec_label(specs[s]), "spec": {b: list(specs[s][b]) for b in BLOCKS},
                     "plane_share": share[s], "kmaceq_px": C_of[s], "points": rep[s],
                     "rate_mbps": R[:, i].tolist(), "mse": D[:, i].tolist(),
                     "mean_rate_change_pct_vs_fp32": float(d_rate.mean()),
                     "mean_psnr_change_db_vs_fp32": float(d_psnr.mean()),
                     "pointwise_dominated_by": dom or None, "rate_points_used": rates_used or None})
    stream = spec_label(specs[int(W_spec[ia, ig])])
    print(f"\n  streaming point (lambda {STREAMING[0]}, gamma {STREAMING[1]}): {stream}")
    print(f"  pointwise-dominated configurations among the admissible: {len(dominated)} of {len(idx)} points; "
          f"they win {100*dom_share:.1f}% of the plane")

    tag = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"winners{tag}.json"), "w") as fh:
        json.dump({"cells": args.cells, "corpus": data["corpus"], "rate_points": data["rates"],
                   "units": {"D": "MSE (8-bit RGB)", "R": "Mb/s at 1920x1080, 30 Hz (bpp x 62.208)",
                             "C": f"kMAC-equivalent/pixel, {args.complexity}",
                             "lambda_gamma": "dB = 10 log10 of the linear weight"},
                   "cost": {"curve": "curve cost, ICIP 2026 Eqs. 7-9",
                            "point": "every (configuration, rate point) is a point; lowest J wins"}[args.cost],
                   "lambda_db": list(args.lam_db), "gamma_db": list(args.gam_db), "grid": args.grid,
                   "max_mse_ratio": args.max_mse_ratio, "n_points": len(names), "n_configurations": len(uniq),
                   "n_admissible_points": int(adm.sum()), "n_admissible_configurations": n_spec_adm,
                   "n_winners": len(order), "fp32": {"rate_mbps": R[:, fp].tolist(), "mse": D[:, fp].tolist(),
                                                     "kmaceq_px": float(C[0, fp])},
                   "streaming": {"lambda": STREAMING[0], "gamma": STREAMING[1], "winner": stream},
                   "pointwise_dominated": {"n_points": len(dominated), "plane_share_won": dom_share},
                   "winners": rows}, fh, indent=1)
    print(f"winners -> {os.path.join(args.out_dir, f'winners{tag}.json')}")

    style()
    filt = f"MSE ≤ {args.max_mse_ratio:g}× FP32".replace(".", ",") if args.max_mse_ratio > 0 else "sem filtro"
    kind = {"curve": "custo de curva", "point": "custo por ponto"}[args.cost]
    title = f"{len(order)} vencedoras de {n_spec_adm} configurações — {kind}, {filt}"
    fig_map(W_spec, specs, order, share, C_of, lam_db, gam_db, title,
            os.path.join(args.out_dir, f"mapa_vencedores{tag}.png"), top=args.top)
    fig_projections(data, adm, spec_id, named_slots(order, share, args.top), specs,
                    os.path.join(args.out_dir, f"nuvem_projecoes{tag}.png"))
    fig_block_bits(W_point, meta, lam_db, gam_db, os.path.join(args.out_dir, f"mapa_bits_por_bloco{tag}.png"))
    fig_cost(kept[fp_local], lam_db, gam_db, "FP32", os.path.join(args.out_dir, f"custo_J_fp32{tag}.png"))

    # readable variants: colour by the winner's complexity, the pair each block gets, and the ties
    s_star = int(W_spec[ia, ig])
    r_star = next(r for r in rows if r["label"] == stream)
    sub = (f"cor = complexidade da vencedora · linhas = fronteiras · ★ streaming do artigo: {stream}, "
           f"{pt(C_of[s_star])} kMAC-eq/px, taxa {'+' if r_star['mean_rate_change_pct_vs_fp32'] >= 0 else ''}"
           f"{pt(r_star['mean_rate_change_pct_vs_fp32'], 2)}%, {pt(r_star['mean_psnr_change_db_vs_fp32'], 2)} dB")
    fig_map_complexity(W_spec, specs, C_of, lam_db, gam_db, title, sub,
                       os.path.join(args.out_dir, f"mapa_complexidade{tag}.png"),
                       dominated=np.isin(W_point, list(dominated)), star_label=stream)
    n_lab, n_win = fig_map_numbered(W_spec, specs, C_of, rows, lam_db, gam_db, title,
                                    os.path.join(args.out_dir, f"mapa_numerado{tag}.png"),
                                    dominated=np.isin(W_point, list(dominated)))
    print(f"  numbered map: {n_lab} of {n_win} winners carry their number on the map")
    fig_block_pairs(W_point, meta, lam_db, gam_db, os.path.join(args.out_dir, f"mapa_pares_por_bloco{tag}.png"))
    ties = near_ties(D, R, C, idx, spec_id, lam, gam, args.cost)
    fig_ties(ties, lam_db, gam_db, f"Onde o nome da vencedora é questão de empate — {kind}",
             f"em {100 * (ties > 1).mean():.0f}% do plano há mais de uma configuração a até 1% do melhor custo".replace(".", ","),
             os.path.join(args.out_dir, f"mapa_empates{tag}.png"))


if __name__ == "__main__":
    main()
