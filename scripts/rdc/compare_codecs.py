"""The two codecs side by side, over candidate sets of the same structure.

Each codec contributes fp32, the uniform family (tf_enhanced), one block at each of the 9 pairs
W{10,8,6}A{12,10,8} and, unless --no_factorial, the decoder factorial (g_s, hyper and context in
fp32 or one of those pairs, g_a in fp32). Writes the per-block sensitivity, the sum-of-blocks
check, complexity maps under both costs and resumo.json. On the maps, a configuration's complexity
is the mean of its C over the rate points.

    python scripts/rdc/compare_codecs.py [--no_factorial]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import (BLOCKS, STREAMING, fig_map_complexity, load, near_ties,  # noqa: E402
                             pointwise_dominated, save, spec_label, style, winners_map)

FP32 = (32, 32)
GRID = {(w, a) for w in (10, 8, 6) for a in (12, 10, 8)}
DEC = ["g_s", "hyper", "context"]
NAMES = {"wacnn": "WACNN + STanH", "cheng2020": "Cheng2020-attn"}
BLOCK_NAME = {"g_a": "análise g_a (codificador)", "g_s": "síntese g_s", "hyper": "hiperprior", "context": "contexto"}
BLOCK_COLOUR = {"g_s": "#2a78d6", "hyper": "#eb6834", "context": "#1baf7a", "g_a": "#898781"}
BLOCK_MARK = {"g_a": "o", "g_s": "o", "hyper": "s", "context": "D"}


def spec_of(meta):
    return tuple(tuple(meta["spec"][b]) for b in BLOCKS)


def merged(patterns):
    """Columns of several sweeps of one codec, the first pattern winning on shared names."""
    parts = [load(p, "dec") for p in patterns if glob.glob(p)]
    base = parts[0]
    for other in parts[1:]:
        if other["rates"] != base["rates"]:
            raise SystemExit(f"rate points differ: {base['rates']} vs {other['rates']}")
        new = [i for i, n in enumerate(other["names"]) if n not in set(base["names"])]
        for k in ("D", "R", "C"):
            base[k] = np.concatenate([base[k], other[k][:, new]], axis=1)
        base["names"] = base["names"] + [other["names"][i] for i in new]
        base["meta"] = base["meta"] + [other["meta"][i] for i in new]
    return base


def in_set(meta, factorial):
    s = dict(zip(BLOCKS, spec_of(meta)))
    fam = meta["family"]
    if fam == "fp32":
        return True
    if meta.get("scheme") != "tf_enhanced":
        return False
    if fam == "uniform":
        return True
    quantized = [b for b in BLOCKS if s[b] != FP32]
    if not all(s[b] in GRID for b in quantized):
        return False
    if len(quantized) == 1:
        return True
    return factorial and s["g_a"] == FP32


def subset(data, keep):
    idx = np.nonzero(keep)[0]
    out = dict(data)
    for k in ("D", "R", "C"):
        out[k] = data[k][:, idx]
    out["names"] = [data["names"][i] for i in idx]
    out["meta"] = [data["meta"][i] for i in idx]
    return out


def one_block_rows(data):
    D, R, names, meta = data["D"], data["R"], data["names"], data["meta"]
    fp = names.index("fp32")
    rows = []
    for i, m in enumerate(meta):
        s = spec_of(m)
        q = [k for k in range(len(BLOCKS)) if s[k] != FP32]
        if m["family"] == "fp32" or len(q) != 1:
            continue
        b = BLOCKS[q[0]]
        rows.append({"block": b, "pair": f"W{s[q[0]][0]}A{s[q[0]][1]}",
                     "rate_pct": float(100 * np.mean(R[:, i] / R[:, fp] - 1)),
                     "mse_pct": float(100 * np.mean(D[:, i] / D[:, fp] - 1)),
                     "rate_exact_zero": bool(np.all(R[:, i] == R[:, fp]))})
    return rows


def fig_sensitivity(rows_by_codec, path):
    fig, axes = plt.subplots(1, len(rows_by_codec), figsize=(4.0 * len(rows_by_codec), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (codec, rows) in zip(axes, rows_by_codec.items()):
        for b in BLOCKS:
            pts = [r for r in rows if r["block"] == b]
            hollow = b == "g_a"
            ax.scatter([r["mse_pct"] for r in pts], [r["rate_pct"] for r in pts], s=22, marker=BLOCK_MARK[b],
                       label=BLOCK_NAME[b], zorder=3, facecolors="none" if hollow else BLOCK_COLOUR[b],
                       edgecolors=BLOCK_COLOUR[b] if hollow else "white", linewidths=0.8 if hollow else 0.5)
        for axis in ("x", "y"):
            getattr(ax, f"set_{axis}scale")("symlog", linthresh=0.1, linscale=0.6)
        # some blocks lower the MSE or the rate a little: the axes reach below zero
        lo = min(min(r[k] for rs in rows_by_codec.values() for r in rs) for k in ("mse_pct", "rate_pct"))
        ticks = ([-1] if lo < -0.5 else []) + [0, 0.1, 1, 10, 100]
        labels = [f"{t:g}".replace(".", ",").replace("-", "\u2212") for t in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set_xlim(min(-0.03, 1.4 * lo), 400)
        ax.set_ylim(min(-0.03, 1.4 * lo), 400)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[codec], loc="left")
        ax.set_xlabel("variação do MSE contra o FP32 (%)")
    axes[0].set_ylabel("variação da taxa contra o FP32 (%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.text(0.01, -0.04, "Cada bloco quantizado sozinho, nos 9 pares W{10,8,6}A{12,10,8}; média dos pontos de taxa. "
             "Eixos simétrico-log, lineares abaixo de 0,1%.", fontsize=7, color="#52514e")
    save(fig, path)


def additivity(data):
    """Measured against summed relative change of rate and MSE, multi-block decoder configurations."""
    D, R, meta = data["D"], data["R"], data["meta"]
    fp = data["names"].index("fp32")
    one = {}
    for i, m in enumerate(meta):
        s = dict(zip(BLOCKS, spec_of(m)))
        q = [b for b in BLOCKS if s[b] != FP32]
        if m["family"] != "uniform" and len(q) == 1:
            one[(q[0], s[q[0]])] = i
    obs_r, obs_d, sum_r, sum_d, n_a8 = [], [], [], [], []
    for i, m in enumerate(meta):
        s = dict(zip(BLOCKS, spec_of(m)))
        q = [b for b in BLOCKS if s[b] != FP32]
        if m["family"] == "uniform" or len(q) < 2 or not all((b, s[b]) in one for b in q):
            continue
        obs_r.append(100 * (R[:, i] / R[:, fp] - 1))
        obs_d.append(100 * (D[:, i] / D[:, fp] - 1))
        sum_r.append(100 * sum(R[:, one[(b, s[b])]] / R[:, fp] - 1 for b in q))
        sum_d.append(100 * sum(D[:, one[(b, s[b])]] / D[:, fp] - 1 for b in q))
        n_a8.append(sum(s[b][1] == 8 for b in q))
    if not obs_r:
        return None
    obs_r, obs_d, sum_r, sum_d = map(np.array, (obs_r, obs_d, sum_r, sum_d))
    n_a8 = np.array(n_a8)

    def st(o, p, mask):
        e = np.abs(o[mask] - p[mask])
        return {"median_pp": float(np.median(e)), "p95_pp": float(np.percentile(e, 95)), "max_pp": float(e.max()),
                "corr": float(np.corrcoef(o[mask].ravel(), p[mask].ravel())[0, 1]),
                "observed_max_pct": float(o[mask].max()), "bias_pp": float((o[mask] - p[mask]).mean())}
    out = {"n_configurations": int(len(obs_r)), "arrays": (obs_r, sum_r, obs_d, sum_d)}
    for name, mask in (("all", n_a8 >= 0), ("no_block_at_A8", n_a8 == 0), ("three_blocks_at_A8", n_a8 == 3)):
        if mask.any():
            out[name] = {"n": int(mask.sum()), "rate": st(obs_r, sum_r, mask), "mse": st(obs_d, sum_d, mask)}
    return out


def fig_additivity(adds, path):
    fig, axes = plt.subplots(2, len(adds), figsize=(3.3 * len(adds), 6.2), squeeze=False)
    for c, (codec, a) in enumerate(adds.items()):
        obs_r, sum_r, obs_d, sum_d = a["arrays"]
        for r, (o, p, what, k) in enumerate(((obs_r, sum_r, "taxa", "rate"), (obs_d, sum_d, "MSE", "mse"))):
            ax = axes[r, c]
            hi = 1.05 * max(o.max(), p.max())
            lo = min(0.0, o.min(), p.min())
            ax.plot([lo, hi], [lo, hi], color="#898781", lw=0.7, ls="--")
            ax.scatter(p.ravel(), o.ravel(), s=3, color="#2a78d6", alpha=0.35, linewidths=0, rasterized=True)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.grid(True)
            ax.set_axisbelow(True)
            t = a["all"][k]
            ax.text(0.04, 0.96, f"|erro| mediana {t['median_pp']:.2f} p.p.\np95 {t['p95_pp']:.2f} p.p.\n"
                                f"r = {t['corr']:.3f}".replace(".", ","), transform=ax.transAxes, va="top", fontsize=7)
            ax.set_title(f"{NAMES[codec]} — {what}", loc="left")
            ax.set_xlabel("soma dos blocos sozinhos (%)")
            if c == 0:
                ax.set_ylabel("medido (%)")
    save(fig, path)


def codec_maps(codec, data, out, grid, max_mse_ratio):
    D, R, C, names, meta = data["D"], data["R"], data["C"], data["names"], data["meta"]
    fp = names.index("fp32")
    adm = (D <= max_mse_ratio * D[:, [fp]]).all(axis=0)
    idx = np.nonzero(adm)[0]
    key = [spec_of(m) for m in meta]
    uniq = sorted(set(key))
    spec_id = np.array([uniq.index(k) for k in key])
    specs = [dict(zip(BLOCKS, k)) for k in uniq]
    lam_db = gam_db = np.linspace(-60, 40, grid)
    lam = gam = 10 ** (lam_db / 10)
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ia, ig = np.argmin(abs(lam_db - sx)), np.argmin(abs(gam_db - sy))
    dominated = pointwise_dominated(D, R, C, idx)
    family = np.array([m["family"] if m["family"] != "mixed" else "factorial" for m in meta])
    res = {"n_configurations": len(uniq), "n_admissible": int(len({spec_id[i] for i in idx})),
           "fp32": {"bpp": (R[:, fp] / (1920 * 1080 * 30 / 1e6)).tolist(), "psnr_of_mean_mse": (10 * np.log10(255 ** 2 / D[:, fp])).tolist(),
                    "kmaceq_px_per_rate": C[:, fp].tolist()}}
    for cost in ("curve", "point"):
        W_local, _, _ = winners_map(D[:, idx], R[:, idx], C[:, idx], lam, gam, cost)
        W_point = idx[W_local]
        W_spec = spec_id[W_point]
        win = np.unique(W_spec)
        C_of = {int(s): float(C[:, np.nonzero(spec_id == s)[0][0]].mean()) for s in win}
        i_star = int(W_point[ia, ig])
        dom = np.isin(W_point, list(dominated))
        ties = near_ties(D, R, C, idx, spec_id, lam, gam, cost)
        r = {"n_winners": int(len(win)),
             "share_by_family": {f: float((family[W_point] == f).mean()) for f in sorted(set(family))},
             "fp32_share": float((W_point == fp).mean()), "dominated_share": float(dom.mean()),
             "near_ties_more_than_one_share": float((ties > 1).mean()),
             "streaming": {"winner": spec_label(meta[i_star]["spec"]), "kmaceq_px_mean": C_of[int(spec_id[i_star])],
                           "times_below_fp32": float(C[:, fp].mean() / C_of[int(spec_id[i_star])]),
                           "rate_change_pct": float(100 * np.mean(R[:, i_star] / R[:, fp] - 1)),
                           "psnr_change_db_of_mean_mse": float(np.mean(10 * np.log10(D[:, fp] / D[:, i_star])))},
             "winners_by_area": sorted([{"label": spec_label(specs[s]), "share": float((W_spec == s).mean()),
                                         "kmaceq_px_mean": C_of[s]} for s in win], key=lambda x: -x["share"])}
        res[cost] = r
        kind = {"curve": "custo de curva", "point": "custo por ponto"}[cost]
        st = r["streaming"]
        title = f"{NAMES[codec]}: {r['n_winners']} vencedoras de {res['n_admissible']} configurações — {kind}"
        sub = (f"cor = complexidade média da vencedora · ★ streaming: {st['winner']}, "
               f"{st['kmaceq_px_mean']:.1f} kMAC-eq/px ({st['times_below_fp32']:.1f}× abaixo do FP32), "
               f"taxa {st['rate_change_pct']:+.2f}%, {st['psnr_change_db_of_mean_mse']:+.2f} dB").replace(".", ",")
        fig_map_complexity(W_spec, specs, C_of, lam_db, gam_db, title, sub,
                           os.path.join(out, f"mapa_complexidade_{codec}_{'curva' if cost == 'curve' else 'ponto'}.png"),
                           dominated=dom if cost == "curve" else None, star_label=st["winner"],
                           fp32_label="/".join(f"{c:.0f}" for c in sorted(set(np.round(C[:, fp], 1)))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wacnn", default="results/rdc/cells_wa/kodak__*.json,results/rdc/cells_wa_factorial/kodak__*.json")
    ap.add_argument("--cheng2020", default="results/rdc/cells_wa_cheng2020/kodak__*.json")
    ap.add_argument("--no_factorial", action="store_true", help="Leave the decoder factorial out of both sets.")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0)
    ap.add_argument("--grid", type=int, default=400)
    ap.add_argument("--out", default="results/rdc/comparacao")
    args = ap.parse_args()

    style()
    os.makedirs(args.out, exist_ok=True)
    summary, sens, adds = {"no_factorial": args.no_factorial, "max_mse_ratio": args.max_mse_ratio}, {}, {}
    for codec in ("wacnn", "cheng2020"):
        data = merged(getattr(args, codec).split(","))
        has_fact = any(m["family"] == "mixed" and len([b for b in DEC if tuple(m["spec"][b]) != FP32]) >= 2
                       for m in data["meta"])
        keep = np.array([in_set(m, has_fact and not args.no_factorial) for m in data["meta"]])
        data = subset(data, keep)
        fam = {}
        for m in data["meta"]:
            fam[m["family"]] = fam.get(m["family"], 0) + 1
        print(f"{NAMES[codec]}: {len(data['rates'])} rate points {data['rates']}; {len(data['names'])} candidates {fam}")
        sens[codec] = one_block_rows(data)
        add = additivity(data) if has_fact and not args.no_factorial else None
        if add:
            adds[codec] = add
            print(f"  sum of blocks over {add['n_configurations']} multi-block configurations: rate |err| median "
                  f"{add['all']['rate']['median_pp']:.2f} p95 {add['all']['rate']['p95_pp']:.2f} pp; MSE median "
                  f"{add['all']['mse']['median_pp']:.2f} p95 {add['all']['mse']['p95_pp']:.2f} pp")
        summary[codec] = {"additivity": {k: v for k, v in (add or {}).items() if k != "arrays"},"rate_points": data["rates"], "candidates_by_family": fam,
                          "one_block": sens[codec], **codec_maps(codec, data, args.out, args.grid, args.max_mse_ratio)}
        for cost in ("curve", "point"):
            r = summary[codec][cost]
            print(f"  [{cost}] {r['n_winners']} winners; FP32 {100*r['fp32_share']:.1f}%; streaming {r['streaming']['winner']} "
                  f"({r['streaming']['kmaceq_px_mean']:.1f} kMAC-eq/px, {r['streaming']['rate_change_pct']:+.2f}% rate, "
                  f"{r['streaming']['psnr_change_db_of_mean_mse']:+.2f} dB); families "
                  + ", ".join(f"{k} {100*v:.1f}%" for k, v in r["share_by_family"].items()))
    fig_sensitivity(sens, os.path.join(args.out, "sensibilidade_por_bloco.png"))
    if adds:
        fig_additivity(adds, os.path.join(args.out, "soma_dos_blocos.png"))
    with open(os.path.join(args.out, "resumo.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"-> {os.path.join(args.out, 'resumo.json')}")


if __name__ == "__main__":
    main()
