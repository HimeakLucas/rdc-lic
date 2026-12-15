"""Group near-tied configurations so the application map shows fewer elements.

With e_i = J_i / J_best - 1 on the maps' grid and admissibility filter:
  groups  complete-linkage clusters of configurations with |e_i - e_j| <= eps wherever either one is
          within eps of the best; the map can name the winner's group without loss
  cover   the fewest configurations keeping one within eps of the best everywhere (set cover by integer
          programming, greedy fallback), ties broken by the lowest mean excess cost
A configuration's calibration schemes are alternatives inside it, as in the maps.

    python scripts/rdc/tie_groups.py --cost curve|point
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from application_map import (BLOCKS, BLOCK_LETTER, INK, INK2, MUTED, STREAMING, _axes_words,  # noqa: E402
                             _label_region, colour, cost_row, load, pair_tag, pt, save, spec_label, style)

EPS_TABLE = (0.0025, 0.005, 0.01, 0.02, 0.05)


def spec_costs(D, R, C, idx, sid, lam, gam, cost):
    """Cost of every admissible spec at every application, the best of its measured points.

    Returns the spec ids (sorted) and J with shape (len(lam), len(gam), n_specs), float32.
    """
    order = np.argsort(sid, kind="stable")
    uniq, starts = np.unique(sid[order], return_index=True)
    cols = idx[order]
    out = np.empty((len(lam), len(gam), len(uniq)), dtype=np.float32)
    for a, l in enumerate(lam):
        J = cost_row(D[:, cols], R[:, cols], C[:, cols], l, gam, cost)[0]
        out[a] = np.minimum.reduceat(J, starts, axis=1)
    return uniq, out


def interchange_distance(E, eps):
    """Pairwise max |e_i - e_j| over the applications where min(e_i, e_j) <= eps. E is (n_app, k)."""
    k = E.shape[1]
    d = np.zeros((k, k))
    for i in range(k - 1):
        a, b = E[:, i:i + 1], E[:, i + 1:]
        rel = np.minimum(a, b) <= eps
        diff = np.where(rel, np.abs(a - b), 0.0)
        d[i, i + 1:] = d[i + 1:, i] = diff.max(axis=0)
    return d


def groups_of(E, eps):
    """Complete-linkage groups (labels 0..g-1) of the columns of E that come within eps somewhere."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    near = np.nonzero(E.min(axis=0) <= eps)[0]
    if len(near) == 1:
        return near, np.zeros(1, dtype=int)
    d = interchange_distance(E[:, near], eps)
    Z = linkage(squareform(d, checks=False), method="complete")
    return near, fcluster(Z, t=eps, criterion="distance") - 1


def min_cover(E, eps):
    """Fewest columns of E such that every row has one at or below eps. Returns (columns, exact?)."""
    A = E <= eps
    useful = np.nonzero(A.any(axis=0))[0]
    rows = np.unique(A[:, useful], axis=0)
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        res = milp(c=np.ones(len(useful)), constraints=LinearConstraint(rows.astype(float), lb=1, ub=np.inf),
                   integrality=np.ones(len(useful)), bounds=Bounds(0, 1), options={"time_limit": 120})
        if res.success:
            return useful[np.nonzero(res.x > 0.5)[0]], True
    except ImportError:
        pass
    left, chosen = np.ones(len(rows), dtype=bool), []
    while left.any():
        k = int(np.argmax(rows[left].sum(axis=0)))
        chosen.append(useful[k])
        left &= ~rows[:, k]
    return np.array(chosen), False


def best_min_cover(E, E_obj, eps, k, exclude=(), time_limit=600):
    """Among the covers of size k, the one with the lowest mean excess cost.

    Coverage is enforced on every row of E (the full grid); the mean excess, the tie-break, is
    taken over the rows of E_obj (a sub-grid, to keep the program small). Each sub-grid
    application is assigned to one chosen configuration within eps of the best (y), which can
    only be a chosen one (y <= x); minimising the assigned excess picks the cheapest chosen one.
    `exclude` lists earlier solutions (column sets) that are cut off, to find the runner-up.
    Returns (columns, mean excess on E_obj, solved to optimality?).
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, vstack
    A = E <= eps
    cand = np.nonzero(A.any(axis=0))[0]
    n = len(cand)
    rows = np.unique(A[:, cand], axis=0).astype(float)
    g_idx, s_idx = np.nonzero(E_obj[:, cand] <= eps)
    m, G = len(g_idx), E_obj.shape[0]
    cost = np.concatenate([np.zeros(n), E_obj[g_idx, cand[s_idx]] / G])
    assign = coo_matrix((np.ones(m), (g_idx, n + np.arange(m))), shape=(G, n + m))
    link = coo_matrix((np.concatenate([np.ones(m), -np.ones(m)]),
                       (np.concatenate([np.arange(m), np.arange(m)]), np.concatenate([n + np.arange(m), s_idx]))),
                      shape=(m, n + m))
    cover = coo_matrix(np.hstack([rows, np.zeros((len(rows), m))]))
    size = coo_matrix(np.concatenate([np.ones(n), np.zeros(m)])[None, :])
    cons = [LinearConstraint(assign.tocsr(), lb=1, ub=1), LinearConstraint(link.tocsr(), lb=-np.inf, ub=0),
            LinearConstraint(cover.tocsr(), lb=1, ub=np.inf), LinearConstraint(size.tocsr(), lb=k, ub=k)]
    for ex in exclude:
        cut = np.zeros(n + m)
        cut[np.searchsorted(cand, ex)] = 1
        cons.append(LinearConstraint(cut[None, :], lb=-np.inf, ub=k - 1))
    res = milp(c=cost, constraints=cons, integrality=np.concatenate([np.ones(n), np.zeros(m)]),
               bounds=Bounds(0, 1), options={"time_limit": time_limit})
    if res.x is None:
        return None, None, False
    return cand[np.nonzero(res.x[:n] > 0.5)[0]], float(res.fun), res.status == 0


def spec_spread(specs):
    """'s 8/10, 10/12 · h 8/10 · c 8/10': the pairs each block takes across a group (FP32 blocks omitted)."""
    parts = []
    for b in BLOCKS:
        pairs = sorted({tuple(s[b]) for s in specs}, key=lambda p: (-p[0], -p[1]))
        if pairs == [(32, 32)]:
            continue
        parts.append(f"{BLOCK_LETTER[b]} " + ", ".join("FP32" if p == (32, 32) else f"{p[0]}/{p[1]}" for p in pairs))
    return " · ".join(parts) if parts else "FP32"


def fig_labels(lab, names, C_of, share, lam_db, gam_db, title, subtitle, path, legend_title):
    """Map of a few labels, numbered by increasing complexity, boundaries in white, key on the side."""
    k = len(names)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.imshow(lab.T, origin="lower", aspect="auto", interpolation="nearest",
              extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]],
              cmap=ListedColormap([colour(i) for i in range(k)]), vmin=-0.5, vmax=k - 0.5)
    edge = np.zeros(lab.shape, dtype=bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    over = np.zeros(lab.shape + (4,))
    over[edge] = (1, 1, 1, 1)
    ax.imshow(over.transpose(1, 0, 2), origin="lower", aspect="auto", interpolation="nearest",
              extent=[lam_db[0], lam_db[-1], gam_db[0], gam_db[-1]])
    for i in range(k):
        _label_region(ax, lab == i, lam_db, gam_db, str(i + 1), INK if colour(i) == "#eda100" else "#ffffff",
                      fontsize=8, min_depth=4, keep_clear=3.0)
    sx, sy = 10 * np.log10(STREAMING[0]), 10 * np.log10(STREAMING[1])
    ax.plot([sx], [sy], marker="*", markersize=12, color=INK, markeredgecolor="#ffffff", markeredgewidth=0.9,
            linestyle="")
    ia, ig = np.argmin(abs(lam_db - sx)), np.argmin(abs(gam_db - sy))
    _axes_words(ax)
    ax.set_title(title, loc="left", color=INK, pad=18)
    ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=colour(i),
                          label=f"{i + 1}  {names[i]}  · {pt(C_of[i])} · {pt(100 * share[i])}%")
               for i in range(k)]
    handles.append(plt.Line2D([], [], marker="*", linestyle="", markersize=9, color=INK,
                              label=f"streaming do artigo: nº {int(lab[ia, ig]) + 1}"))
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                    title=legend_title, alignment="left", fontsize=6.6 if k <= 14 else 5.4)
    leg.get_title().set_fontsize(7.2)
    leg.get_title().set_color(INK2)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", default="results/rdc/cells_wa/kodak__*.json")
    ap.add_argument("--out_dir", default="results/rdc/mapa_grupos")
    ap.add_argument("--cost", choices=("curve", "point"), default="curve")
    ap.add_argument("--max_mse_ratio", type=float, default=2.0)
    ap.add_argument("--grid", type=int, default=400)
    ap.add_argument("--lam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--gam_db", type=float, nargs=2, default=(-60.0, 40.0))
    ap.add_argument("--eps", type=float, default=0.01, help="Tolerance of the drawn maps (relative cost).")
    ap.add_argument("--tie_step", type=int, default=4,
                    help="Sub-grid step (per axis) on which the tie-break among minimal covers is scored.")
    args = ap.parse_args()

    data = load(args.cells, "dec")
    D, R, C, names, meta = data["D"], data["R"], data["C"], data["names"], data["meta"]
    fp = names.index("fp32")
    adm = (D <= args.max_mse_ratio * D[:, [fp]]).all(axis=0) if args.max_mse_ratio > 0 else np.ones(len(names), bool)
    spec_key = [tuple(tuple(m["spec"][b]) for b in BLOCKS) for m in meta]
    uniq_keys = sorted(set(spec_key))
    spec_id = np.array([uniq_keys.index(k) for k in spec_key])
    idx = np.nonzero(adm)[0]

    lam_db = np.linspace(*args.lam_db, args.grid)
    gam_db = np.linspace(*args.gam_db, args.grid)
    lam, gam = 10 ** (lam_db / 10), 10 ** (gam_db / 10)
    sids, J = spec_costs(D, R, C, idx, spec_id[idx], lam, gam, args.cost)
    specs = [dict(zip(BLOCKS, uniq_keys[s])) for s in sids]
    labels = [spec_label(s) for s in specs]
    C_spec = np.array([C[0, np.nonzero(spec_id == s)[0][0]] for s in sids])
    shape = J.shape[:2]
    E = (J / J.min(axis=2, keepdims=True) - 1.0).reshape(-1, len(sids))
    W = J.reshape(-1, len(sids)).argmin(axis=1)
    n_win = len(np.unique(W))
    kind = {"curve": "custo de curva", "point": "custo por ponto"}[args.cost]
    print(f"{args.cost}: {len(sids)} admissible configurations, {n_win} winners on a {args.grid}^2 grid")

    print(f"\n  {'eps':>6}  {'near':>5}  {'groups':>6}  {'cover':>5}")
    table = []
    for eps in sorted(set(EPS_TABLE) | {args.eps}):
        near, g = groups_of(E, eps)
        win_groups = len(np.unique(g[np.searchsorted(near, W)]))
        cover, exact = min_cover(E, eps)
        table.append({"eps": eps, "near_winners": len(near), "groups_with_a_winner": win_groups,
                      "cover_size": len(cover), "cover_exact": exact})
        print(f"  {100*eps:5.2f}%  {len(near):5d}  {win_groups:6d}  {len(cover):5d}" + ("" if exact else "  (greedy)"))

    # the drawn tolerance, in detail
    eps = args.eps
    near, g = groups_of(E, eps)
    W_group = g[np.searchsorted(near, W)]
    out_groups = []
    for G in np.unique(W_group):
        where = W_group == G
        members = near[g == G]
        worst = E[where][:, members].max(axis=0)
        area = np.array([(W[where] == m).mean() for m in members])
        rep = members[np.lexsort((-area, worst))[0]]
        out_groups.append({"members": [labels[m] for m in members], "representative": labels[int(rep)],
                           "representative_worst_excess": float(E[where][:, rep].max()),
                           "members_worst_excess": float(worst.max()),
                           "plane_share": float(where.mean()), "spread": spec_spread([specs[m] for m in members]),
                           "kmaceq_px": [float(C_spec[members].min()), float(C_spec[members].max())],
                           "_rep": int(rep), "_id": int(G)})
    out_groups.sort(key=lambda o: (C_spec[o["_rep"]], -o["plane_share"]))
    lab_g = np.empty(W_group.shape, dtype=int)
    for k, o in enumerate(out_groups):
        lab_g[W_group == o["_id"]] = k
    print(f"\n  groups at {100*eps:g}% ({len(out_groups)} with a winner):")
    for k, o in enumerate(out_groups):
        print(f"  {k+1:2d}  {100*o['plane_share']:5.1f}%  {len(o['members']):3d} members  "
              f"C {o['kmaceq_px'][0]:6.1f}-{o['kmaceq_px'][1]:6.1f}  rep {o['representative']:<22} {o['spread']}")

    first, exact = min_cover(E, eps)
    k = len(first)
    E_obj = E.reshape(shape + (-1,))[::args.tie_step, ::args.tie_step].reshape(-1, len(sids))

    def full_mean(cols):
        return float(E[:, cols].min(axis=1).mean())

    cover, obj, opt = best_min_cover(E, E_obj, eps, k)
    tie = {"objective": f"mean excess over every {args.tie_step}th grid point per axis "
                        f"({E_obj.shape[0]} applications)",
           "first_cover_found": sorted(labels[c] for c in first), "first_cover_mean_excess": full_mean(first)}
    if cover is None:
        print("  tie-break failed; keeping the first cover found")
        cover = first
    else:
        second, obj2, opt2 = best_min_cover(E, E_obj, eps, k, exclude=[cover])
        tie.update({"chosen_objective": obj, "chosen_optimal": opt, "chosen_mean_excess": full_mean(cover)})
        if second is not None:
            tie.update({"runner_up": sorted(labels[c] for c in second), "runner_up_objective": obj2,
                        "runner_up_optimal": opt2, "runner_up_mean_excess": full_mean(second),
                        "runner_up_differs_in": sorted(set(labels[c] for c in second) ^ set(labels[c] for c in cover))})
        print(f"\n  tie-break among covers of {k}: mean excess {100*full_mean(cover):.4f}% "
              f"(first cover found: {100*full_mean(first):.4f}%)" + ("" if opt else " [not proven optimal]"))
        if second is not None:
            print(f"  runner-up: mean excess {100*full_mean(second):.4f}%, differs in {tie['runner_up_differs_in']}")
    cover = cover[np.argsort(C_spec[cover])]
    Wc = cover[E[:, cover].argmin(axis=1)]
    extra = E[np.arange(len(W)), Wc]
    pos = np.full(len(sids), -1)
    pos[cover] = np.arange(len(cover))
    lab_c = pos[Wc]
    out_cover = [{"configuration": labels[c], "kmaceq_px": float(C_spec[c]), "plane_share": float((Wc == c).mean()),
                  "spec": {b: list(specs[c][b]) for b in BLOCKS}} for c in cover]
    print(f"\n  cover at {100*eps:g}%: {len(cover)} configurations ({'exact' if exact else 'greedy'}); "
          f"extra cost max {100*extra.max():.3f}%, p95 {100*np.percentile(extra, 95):.3f}%, "
          f"mean {100*extra.mean():.4f}%")
    for o in out_cover:
        print(f"      {100*o['plane_share']:5.1f}%  C {o['kmaceq_px']:6.1f}  {o['configuration']}")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = {"curve": "curva", "point": "ponto"}[args.cost]
    with open(os.path.join(args.out_dir, f"grupos_{tag}.json"), "w") as fh:
        json.dump({"cells": args.cells, "cost": args.cost, "max_mse_ratio": args.max_mse_ratio, "grid": args.grid,
                   "lambda_db": list(args.lam_db), "gamma_db": list(args.gam_db),
                   "n_admissible_configurations": len(sids), "n_winners": n_win,
                   "excess": "e = J / J_best - 1 at each application; eps is a bound on e",
                   "by_eps": table, "eps": eps,
                   "groups": [{k: v for k, v in o.items() if not k.startswith("_")} for o in out_groups],
                   "cover": {"exact": exact, "size": k, "tie_break": tie, "configurations": out_cover,
                             "extra_cost": {"max": float(extra.max()), "p95": float(np.percentile(extra, 95)),
                                            "mean": float(extra.mean())}}}, fh, indent=1)
    print(f"json -> {os.path.join(args.out_dir, f'grupos_{tag}.json')}")

    style()
    e_txt = pt(100 * eps, 1 if 100 * eps % 1 else 0)
    fig_labels(lab_g.reshape(shape), [f"{o['representative']} (+{len(o['members']) - 1})" if len(o["members"]) > 1
                                      else o["representative"] for o in out_groups],
               [C_spec[o["_rep"]] for o in out_groups], [o["plane_share"] for o in out_groups], lam_db, gam_db,
               f"{len(out_groups)} grupos no lugar de {n_win} vencedoras — {kind}",
               f"no mesmo grupo, qualquer configuração fica a até {e_txt}% do melhor custo onde o grupo vence",
               os.path.join(args.out_dir, f"mapa_grupos_{tag}.png"),
               "nº  representante (+ outras do grupo) · kMAC-eq/px · plano")
    fig_labels(lab_c.reshape(shape), [o["configuration"] for o in out_cover], [o["kmaceq_px"] for o in out_cover],
               [o["plane_share"] for o in out_cover], lam_db, gam_db,
               f"{len(cover)} configurações bastam a até {e_txt}% do ótimo — {kind}",
               f"o menor conjunto que fica a até {e_txt}% do melhor custo em todo o plano; "
               f"custo extra máx {pt(100 * extra.max(), 2)}%, médio {pt(100 * extra.mean(), 3)}%",
               os.path.join(args.out_dir, f"mapa_cobertura_{tag}.png"), "nº  configuração · kMAC-eq/px · plano")


if __name__ == "__main__":
    main()
