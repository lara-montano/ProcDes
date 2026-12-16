"""Panorama de la suite, regla de frontera de PSO y tau entre las suites.

  fig_overview            panorama de la suite y del protocolo (Methods)
  fig_boundary_mechanism  lo que la reflexion le cuesta a PSO por caso base, y su
                          relacion con la fraccion del mejor diseno sobre una cota
  fig_transfer_readings   tau de Kendall entre las suites en cada lectura de la
                          Tabla 2, sobre cuotas y sobre rangos medios

Solo lee artefactos guardados (results/v3); no corre optimizadores. Las cifras que
aparecen dentro de las figuras salen de esos artefactos.

Uso: python make_figs_overview_mechanism.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.ticker
import numpy as np

import la1_style as st

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
FAMS = ["HEN", "STHE", "COLUMN", "REACTOR", "FLASH", "BATCH"]
WRAP = {"HEN": "heat-exchanger\nnetworks", "STHE": "shell-and-tube\nexchangers",
        "COLUMN": "short-cut\ndistillation", "REACTOR": "non-isothermal\nCSTR trains",
        "FLASH": "flash\ncascades", "BATCH": "batch temperature\nprofiles"}


def _J(name: str) -> dict:
    return json.loads((V3 / name).read_text())


# ----------------------------------------------------------------------------
def suite_counts() -> dict:
    """Instancias, casos base y dimensiones por familia, del archivo de 30 semillas."""
    inst, dims = defaultdict(set), defaultdict(set)
    with open(V3 / "baselines_process_30seeds.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["instance"].startswith("HENYG"):
                continue
            inst[r["domain"]].add(r["instance"])
            dims[r["domain"]].add(int(r["d"]))
    out = {}
    for f in FAMS:
        names = inst[f]
        base = {n for n in names if "_v" not in n}
        out[f] = {"n": len(names), "base": len(base), "d": sorted(dims[f])}
    return out


def fig_overview() -> None:
    c = suite_counts()
    n_inst = sum(v["n"] for v in c.values())
    n_base = sum(v["base"] for v in c.values())
    stats = _J("stats_v3.json")
    assert n_inst == stats["n_proc"], (n_inst, stats["n_proc"])
    # coordenadas en pulgadas, al ancho del texto; letra de 7 a 8.5 pt
    WD, HT = st.TEXTWIDTH, 3.25
    fig = plt.figure(figsize=(WD, HT))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WD); ax.set_ylim(0, HT); ax.axis("off")
    EDGE = st.PRUSSIA

    def box(x, y, w, h):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    ec=EDGE, fc="white", lw=0.7))

    def put(x, y, s, size=7.5, color=st.INK, **kw):
        ax.text(x, y, s, fontsize=size, color=color, va=kw.pop("va", "top"), **kw)

    def arrow(p0, p1):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                                     color=EDGE, lw=0.7, shrinkA=0, shrinkB=0))

    DESC = {"HEN": "heat-exchanger networks", "STHE": "shell-and-tube exchangers",
            "COLUMN": "short-cut distillation", "REACTOR": "CSTR trains",
            "FLASH": "flash cascades", "BATCH": "batch temperature profiles"}

    # suite: tabla compacta, sin color (las familias se colorean en las figuras de datos)
    sx, sw = 0.01, 2.86
    sy, sh = 0.62, HT - 0.63
    box(sx, sy, sw, sh)
    put(sx + 0.09, sy + sh - 0.08, "ProcDes suite", 8.5, weight="semibold")
    put(sx + 0.09, sy + sh - 0.28, f"{n_inst} instances from {n_base} base cases", 7.5, st.MUTED)
    cols = {"name": sx + 0.09, "desc": sx + 0.72, "n": sx + 2.30, "d": sx + 2.40}
    yh = sy + sh - 0.55
    put(cols["name"], yh, "Family", 7, st.MUTED)
    put(cols["n"], yh, "Inst.", 7, st.MUTED, ha="right")
    put(cols["d"], yh, "$d$", 7, st.MUTED)
    ax.plot([sx + 0.09, sx + sw - 0.09], [yh - 0.15] * 2, color=st.RULE, lw=0.5)
    rh = (yh - 0.20 - (sy + 0.08)) / 6
    for k, f in enumerate(FAMS):
        yy = yh - 0.20 - k * rh - rh / 2
        put(cols["name"], yy, f, 7.5, va="center", weight="semibold")
        put(cols["desc"], yy, DESC[f], 7.5, st.MUTED, va="center")
        put(cols["n"], yy, str(c[f]["n"]), 7.5, va="center", ha="right")
        put(cols["d"], yy, ", ".join(str(d) for d in c[f]["d"]), 7.5, va="center")

    # contrato
    cx, cw = 3.07, WD - 3.08
    ch = 1.50; cy = HT - 0.01 - ch
    box(cx, cy, cw, ch)
    put(cx + 0.09, cy + ch - 0.08, "Uniform contract", 8.5, weight="semibold")
    put(cx + 0.09, cy + ch - 0.28, "one status per evaluation", 7.5, st.MUTED)
    rows = [("clean", "Clean", "objective"),
            ("spec", "Specification violated", "objective plus penalty"),
            ("flagged", "Flagged (STHE only)", "objective plus penalty"),
            ("hidden", "Hidden constraint", "no objective; barrier value")]
    for i, (key, lab, use) in enumerate(rows):
        yy = cy + ch - 0.56 - i * 0.255
        ax.add_patch(plt.Rectangle((cx + 0.09, yy - 0.045), 0.09, 0.09, color=st.STATUS[key], lw=0))
        put(cx + 0.25, yy + 0.04, lab, 7.5, va="center")
        put(cx + 0.25, yy - 0.085, use, 7, st.MUTED, va="center")

    # protocolo
    py, ph = 0.62, cy - 0.17 - 0.62
    box(cx, py, cw, ph)
    put(cx + 0.09, py + ph - 0.08, "Protocol", 8.5, weight="semibold")
    put(cx + 0.09, py + ph - 0.28,
        "7 optimizers, 30 seeds each\n"
        "$100d$ evaluations, from 1,000 to 5,000\n"
        "Same runs on 1,080 BBOB instances\n"
        "(24 functions, 9 dimensions, 5 each)", 7.5, linespacing=1.25)

    # salidas
    oy, oh = 0.01, 0.46
    box(0.01, oy, WD - 0.02, oh)
    put(0.10, oy + oh - 0.08, "Outputs", 8.5, weight="semibold")
    put(0.80, oy + oh - 0.08,
        "Win shares, median relative gaps and Kendall's $\\tau$ between the suites, also with\n"
        "PSO reflecting and CMA-ES unit-scaled; 21 landscape features place both suites in one space",
        7.5, linespacing=1.25)

    arrow((sx + sw + 0.01, cy + ch / 2), (cx - 0.01, cy + ch / 2))
    arrow((cx + cw / 2, cy - 0.01), (cx + cw / 2, py + ph + 0.01))
    arrow((cx + cw / 2, py - 0.01), (cx + cw / 2, oy + oh + 0.01))
    st.save_fig(fig, "fig_overview")


# ----------------------------------------------------------------------------
def _symlog_ticks(axis, vals):
    lab = []
    for v in vals:
        if v == 0:
            lab.append("0")
        else:
            lab.append(("−" if v < 0 else "") + f"{abs(v):g}")
    axis.set_ticks(vals)
    axis.set_ticklabels(lab)


def fig_boundary_mechanism() -> None:
    PB = _J("pso_boundary.json")
    gap = PB["part_b"]["per_base_case_gap"]["per_case"]
    bk = PB["part_a"]["best_known_point"]["per_base_case"]
    sp = _J("sensitivity_extras.json")["boundary"]["spearman_bound_frac_vs_gap"]
    assert len(gap) == 19 and set(gap) == set(bk)
    cases = sorted(gap, key=lambda c: (FAMS.index(gap[c]["family"]), c))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(st.TEXTWIDTH, 3.55),
                                 gridspec_kw={"width_ratios": [1.0, 1.0]})
    ys = np.arange(len(cases))[::-1]
    TICKS = [-0.1, -0.01, 0, 0.01, 0.1, 1]
    for y, c in zip(ys, cases):
        e = gap[c]; col = st.FAM[e["family"]]; sig = e["sign_test_seeds_p_holm19"] < 0.05
        a1.plot([0, e["median_paired_gap"]], [y, y], color=col, lw=0.9)
        a1.scatter(e["median_paired_gap"], y, s=16, color=col if sig else "white", edgecolor=col,
                   lw=0.9, zorder=3)
    a1.axvline(0, color=st.INK, lw=0.6)
    a1.set_xscale("symlog", linthresh=1e-2); a1.set_xlim(-0.12, 3)
    a1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    _symlog_ticks(a1.xaxis, TICKS)
    a1.set_yticks(ys, [c.replace("_", " ").replace("COL ", "COLUMN ").replace("CSTR ", "REACTOR ")
                       for c in cases], fontsize=7)
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)
    a1.set_ylim(-0.7, len(cases) - 0.3)
    a1.set_xlabel("Median paired gap\n ")
    st.panel(a1, "a", "Reflection minus projection")
    a1.grid(axis="x")
    for c in cases:
        e = gap[c]; sig = e["sign_test_seeds_p_holm19"] < 0.05; col = st.FAM[e["family"]]
        a2.scatter(bk[c]["frac_bound_extra"]["0.001"], e["median_paired_gap"], s=18,
                   color=col if sig else "white", edgecolor=col, lw=0.9, zorder=3)
    a2.set_yscale("symlog", linthresh=1e-2); a2.set_ylim(-0.12, 3)
    a2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    _symlog_ticks(a2.yaxis, TICKS)
    a2.axhline(0, color=st.INK, lw=0.6)
    a2.set_xlim(-0.04, 0.9)
    a2.set_xlabel("Share of best-known coordinates\non a bound")
    a2.set_ylabel("Median paired gap")
    st.panel(a2, "b", "Gap and design on bounds")
    r3, r9 = sp["additional_tol_1e-3"], sp["additional_tol_1e-9"]
    a2.text(0.03, 0.98, f"Spearman $\\rho$ = {r3['rho']:.2f} (p = {r3['p']:.4f})\n"
            f"exact bound: $\\rho$ = {r9['rho']:.2f} (p = {r9['p']:.3f})",
            transform=a2.transAxes, va="top", fontsize=7, color=st.INK, linespacing=1.3)
    a2.grid(axis="y")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=st.FAM[f], label=f) for f in FAMS]
    handles += [plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=st.INK, mew=0.8,
                           label="not significant")]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.005),
               columnspacing=0.9, handletextpad=0.1, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.5)
    st.save_fig(fig, "fig_boundary_mechanism")


# ----------------------------------------------------------------------------
def fig_transfer_readings() -> None:
    XR = _J("sensitivity_extras.json")["readings"]
    TT = _J("sens_tie_tolerance.json")["readings"]
    HS = _J("hen_fixed_charge.json")["suite_reading"]

    def tie(key):
        t = TT[key]["tau"]
        return {"tau_no_random": t["no_random"], "tau_ci95_no_random_fresh_rng": t["ci95_no_random_fresh_rng"]}

    rows = [("Main configuration", XR["stored"]), ("Ties at $10^{-3}$", tie("tol_1e-03_primary")),
            ("Ties at $10^{-2}$", tie("tol_1e-02_primary")), ("PSO reflection", XR["pso_reflect"]),
            ("PSO reflection, both suites", XR["pso_reflect_both"]), ("CMA-ES per-variable step", XR["cmaes_stds"]),
            ("CMA-ES unit scale", XR["cmaes_norm"]), ("CMA-ES unit scale, both suites", XR["cmaes_norm_both"]),
            ("Both changes", XR["joint"]), ("Both changes, both suites", XR["joint_both"]),
            ("HEN saturating encoding", HS)]
    fig, ax = plt.subplots(figsize=(st.TEXTWIDTH, 3.2))
    for x0, x1, lab, fc in ((-0.45, 0.0, "Inversion", "#D9E1E8"), (0.0, 0.6, "Weak transfer", "#F2F2F2"),
                            (0.6, 1.0, "Partial transfer", "white")):
        ax.axvspan(x0, x1, color=fc, lw=0)
        ax.text((x0 + x1) / 2, len(rows) - 0.45, lab, ha="center", va="bottom", fontsize=7,
                color=st.MUTED)
    for i, (lab, r) in enumerate(rows):
        y = len(rows) - 1 - i
        t, (lo, hi) = r["tau_no_random"], r["tau_ci95_no_random_fresh_rng"]
        ax.plot([lo, hi], [y + 0.15] * 2, color=st.PROCESS, lw=0.9)
        ax.scatter(t, y + 0.15, s=16, color=st.PROCESS, zorder=3, label="Win shares" if i == 0 else None)
        mr = r.get("mean_rank")
        if mr:
            t2, (lo2, hi2) = mr["tau_no_random"], mr["tau_ci95_cluster_bootstrap"]
            ax.plot([lo2, hi2], [y - 0.15] * 2, color=st.MUTED, lw=0.9)
            ax.scatter(t2, y - 0.15, s=16, marker="s", facecolor="white", edgecolor=st.MUTED,
                       lw=0.9, zorder=3, label="Mean ranks" if i == 0 else None)
    ax.set_yticks(range(len(rows))[::-1], [l for l, _ in rows], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.45, 1.0); ax.set_ylim(-0.6, len(rows) + 0.2)
    ax.set_xlabel("Kendall's $\\tau$ between the suites, without random search")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.15), ncol=2)
    fig.tight_layout()
    st.save_fig(fig, "fig_transfer_readings")


def main() -> None:
    st.apply()
    fig_overview()
    fig_boundary_mechanism()
    fig_transfer_readings()


if __name__ == "__main__":
    main()
