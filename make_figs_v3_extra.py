"""Figuras de presupuesto, composicion, mapeo y suites, y dos del SI.

Seis archivos, todos generados desde artefactos congelados de results/ y
results/v3/ — cero numeros a mano:

  fig_budget_restarts      B1: gap vs presupuesto, panel agregado + panel HEN
  fig_status_composition   los 4 desenlaces por caso base (la cedula de la suite)
  fig_mapping_robustness   gate B3: concentracion top-2 i1 -> i1-i5 (slope)
  fig_three_suites         B2: perfil de victorias en 3 suites + espacio de
                           features con las 3 nubes (la historia intervencional)
  fig_si_a5_calibration    SI: FPR por celda del control negativo v4
  fig_si_cluster_props     SI: proporciones de victoria POR CLUSTER (la unidad
                           real de inferencia), proceso vs BBOB

Convencion del workspace: PDF vectorial (publicacion) + PNG lado largo
<= 1800 px (inspeccion). Paleta Okabe-Ito (apta para daltonicos). Las figuras
del SI se dibujan al ancho con que entran en el SI (la1_style.SI_TEXTWIDTH).

Uso:  ~/.venvs/la1/bin/python make_figs_v3_extra.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import la1_style as st
st.apply()

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
V3 = RESULTS / "v3"
FIG = HERE / "figures"

C = st.OPT                      # semantica unica del articulo (la1_style)
OPTS7 = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
FAMS = ["HEN", "STHE", "COLUMN", "REACTOR", "FLASH", "BATCH"]


def save(fig, stem: str) -> None:
    st.save_fig(fig, stem, FIG)


def frac_wins(med: pd.DataFrame) -> pd.DataFrame:
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


# =============================================================================
def fig_budget_restarts() -> None:
    d = json.loads((V3 / "b1_analysis.json").read_text())
    levels = d["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(st.TEXTWIDTH, 2.35))
    panels = [("a", "All 19 base cases",
               {o: [d[f"level_{lv}"]["gap_median"][o] for lv in levels]
                for o in ("PSO", "CMA-ES", "IPOP", "BIPOP")}),
              ("b", "HEN base cases only",
               {o: [d["hen_gap_by_level"][str(lv)][o] for lv in levels]
                for o in ("PSO", "CMA-ES", "IPOP", "BIPOP")})]
    for ax, (letter, title, series) in zip(axes, panels):
        # IPOP y BIPOP dan las mismas medianas: se dibujan como una sola línea
        assert np.allclose(series["IPOP"], series["BIPOP"])
        for o, lab in (("PSO", "PSO"), ("CMA-ES", "CMA-ES"),
                       ("IPOP", "IPOP- and BIPOP-CMA-ES")):
            ax.plot(levels, series[o], marker="o", ls=st.OPT_LS[o], color=C[o],
                    label=lab, lw=1.2, ms=3.5)
        ax.set_xscale("log")
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{lv}×" for lv in levels])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(levels[0] / 1.35, levels[-1] * 1.35)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Budget (multiple of $100d$)")
        st.panel(ax, letter, title)
        ax.grid(axis="y")
    axes[0].set_ylabel("Median relative gap")
    axes[0].legend(loc="upper right")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_budget_restarts")


# =============================================================================
def fig_status_composition() -> None:
    dom = pd.read_csv(RESULTS / "features" / "portfolio_domain.csv")
    work = dom.groupby("instance")["budget"].max().rename("wb")
    d2 = dom.merge(work, on="instance")
    d2 = d2[d2.budget == d2.wb]
    agg = d2.groupby("instance")[["clean_rate", "spec_violation_rate",
                                  "flagged_rate", "hc_rate"]].mean()
    fam_of = lambda n: ("HEN" if n.startswith("HEN") else
                        "STHE" if n.startswith("STHE") else
                        "COLUMN" if n.startswith("COL") else
                        "REACTOR" if n.startswith("CSTR") else
                        "FLASH" if n.startswith("FLASH") else "BATCH")
    agg["fam"] = [fam_of(n) for n in agg.index]
    agg = agg.sort_values(["fam", "clean_rate"],
                          key=lambda s: (s.map({f: i for i, f in
                                         enumerate(FAMS)}) if s.name == "fam"
                                         else s))
    order = [n for f in FAMS for n in agg[agg.fam == f].index]
    agg = agg.loc[order]
    labels = [n.replace("STHE_", "").replace("HEN_", "").replace("COL_", "")
              .replace("CSTR_", "").replace("FLASH_", "").replace("BATCH_", "")
              for n in agg.index]
    layers = [(st.STATUS_LABEL["clean"], "clean_rate", st.STATUS["clean"]),
              (st.STATUS_LABEL["spec"], "spec_violation_rate", st.STATUS["spec"]),
              (st.STATUS_LABEL["flagged"], "flagged_rate", st.STATUS["flagged"]),
              (st.STATUS_LABEL["hidden"], "hc_rate", st.STATUS["hidden"])]
    fig, ax = plt.subplots(figsize=(st.TEXTWIDTH, 2.75))
    x = np.arange(len(agg))
    bottom = np.zeros(len(agg))
    for name, col, color in layers:
        ax.bar(x, agg[col].values, bottom=bottom, color=color, label=name,
               width=0.78, linewidth=0)
        bottom += agg[col].values
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(agg) - 0.4)
    # separadores y nombres de familia
    pos = 0
    for f in FAMS:
        n = (agg.fam == f).sum()
        ax.text(pos + n / 2 - 0.5, 1.03, f, ha="center", va="bottom", fontsize=7.5,
                fontweight="semibold")
        pos += n
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Fraction of the Sobol sample")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.43),
              columnspacing=1.2, handlelength=1.0)
    fig.tight_layout()
    save(fig, "fig_status_composition")


# =============================================================================
def fig_mapping_robustness() -> None:
    fro = json.loads((V3 / "b3_gate_frozen.json").read_text())["concentration"]
    exp = json.loads((V3 / "b3_gate.json").read_text())["concentration"]
    # entra al SI a 0.62 del ancho del texto: se dibuja a ese ancho
    fig, ax = plt.subplots(figsize=(0.62 * st.SI_TEXTWIDTH, 2.9))
    for f in FAMS:
        a, b = fro[f]["top2_conc"], exp[f]["top2_conc"]
        moved = (a - b) > 0.15              # la familia que cae más de 15 puntos
        ax.plot([0, 1], [a, b], marker="o", color=st.FAM[f],
                lw=1.9 if moved else 1.1, ms=4 if moved else 3.2,
                zorder=3 if moved else 2)
        ax.annotate(f, xy=(1, b), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color=st.FAM[f])
    ax.set_xlim(-0.12, 1.32)
    ax.set_ylim(0.5, 1.03)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["1 instance per function\n(i1)",
                        "5 instances per function\n(i1 to i5)"])
    ax.set_ylabel("Top-2 neighbor concentration")
    ax.grid(axis="y")
    fig.tight_layout()
    save(fig, "fig_mapping_robustness")



# =============================================================================
def fig_three_suites() -> None:
    S = json.loads((V3 / "stats_v3.json").read_text())
    B2 = json.loads((V3 / "b2_analysis.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(st.TEXTWIDTH, 2.95),
                             gridspec_kw={"width_ratios": [1, 1.05]})
    # (a) cuotas de victoria, barras horizontales como en la Figura 2
    ax = axes[0]
    y = np.arange(len(OPTS7))[::-1]
    h = 0.27
    proc = np.array([S["a1"][o]["proc_frac"] for o in OPTS7]) * 100
    bbob = np.array([S["a1"][o]["bbob_frac"] for o in OPTS7]) * 100
    cons = np.array([B2["share_constrained"][o] for o in OPTS7]) * 100
    ax.barh(y + h, bbob, h, color=st.SYNTH, label="BBOB (1,080)", linewidth=0)
    ax.barh(y, cons, h, color=st.CONSTR, label="BBOB-constrained (810)", linewidth=0)
    ax.barh(y - h, proc, h, color=st.PROCESS, label="Process design (164)", linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels([st.OPT_LABEL[o] for o in OPTS7])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_xlabel("Instances won (%)")
    st.panel(ax, "a", "Win shares by suite")
    # (b) espacio de features
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    fe_p = pd.read_csv(RESULTS / "instance_space_features.csv")
    fe_p = fe_p[fe_p.domain != "BBOB"]
    fe_b = pd.read_csv(V3 / "features_bbob5.csv")
    fe_c = pd.read_csv(V3 / "features_bbob_constrained.csv")
    both = pd.concat([fe_p, fe_b, fe_c], ignore_index=True)
    M = both.groupby(["instance", "domain"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    Z = (X[:, keep] - X[:, keep].mean(0)) / X[:, keep].std(0)
    U, sv, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    PC = U[:, :2] * sv[:2]
    dom = M.domain.to_numpy()
    ax = axes[1]
    for name, mask, color, sz in [
            ("BBOB", dom == "BBOB", st.SYNTH, 3),
            ("BBOB-constrained", dom == "BBOB-CONS", st.CONSTR, 3),
            ("Process design", (dom != "BBOB") & (dom != "BBOB-CONS"),
             st.PROCESS, 6)]:
        ax.scatter(PC[mask, 0], PC[mask, 1], c=color, s=sz, label=name,
                   linewidths=0)
    var = (sv**2 / (sv**2).sum())[:2]
    ax.set_xlabel(f"PC1 ({var[0]:.0%} of the variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.0%} of the variance)")
    st.panel(ax, "b", "Feature space")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=st.SYNTH, label="BBOB (1,080 instances)"),
                        Patch(color=st.CONSTR, label="BBOB-constrained (810)"),
                        Patch(color=st.PROCESS, label="Process design (164)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.0, columnspacing=1.5)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
    save(fig, "fig_three_suites")


# =============================================================================
def fig_si_a5_calibration() -> None:
    from matplotlib.colors import Normalize, to_rgb
    d = json.loads((V3 / "a5_null_control_v4b.json").read_text())
    cells = d["cells"]
    p0s = sorted({c["p0"] for c in cells})
    sgs = sorted({c["sigma"] for c in cells})
    # la escala de color es la banda exigida [0.03, 0.07]: toda celda con color está dentro
    norm = Normalize(0.03, 0.07)
    cmap = plt.get_cmap(st.CMAP_SEQ)

    def ink_for(v: float) -> str:
        """Negro o blanco, el que contraste más con el color de la celda."""
        rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
               for c in to_rgb(cmap(norm(v)))]
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        return "black" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "white"

    # entra al SI a 0.8 del ancho del texto: se dibuja a ese ancho
    fig, axes = plt.subplots(1, 2, figsize=(0.8 * st.SI_TEXTWIDTH, 2.25), sharey=True)
    for ax, letter, key, title in zip(axes, "ab", ("fpr_welch", "fpr_stud_perm"),
                                      ("Welch $t$ (primary)", "Studentized permutation")):
        Mx = np.array([[next(c[key] for c in cells
                             if c["p0"] == p and c["sigma"] == s)
                        for s in sgs] for p in p0s])
        assert ((Mx >= 0.03) & (Mx <= 0.07)).all(), "celda fuera de la banda"
        im = ax.imshow(Mx, cmap=cmap, norm=norm)
        for i in range(len(p0s)):
            for j in range(len(sgs)):
                ax.text(j, i, f"{Mx[i, j]:.3f}", ha="center", va="center",
                        color=ink_for(Mx[i, j]), fontsize=7.5)
        ax.set_xticks(range(len(sgs)))
        ax.set_xticklabels([f"{s:.1f}" for s in sgs])
        ax.set_xlabel(r"Cluster heterogeneity $\sigma$")
        ax.set_yticks(range(len(p0s)))
        ax.set_yticklabels([f"{p:g}" for p in p0s])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        st.panel(ax, letter, title)
    axes[0].set_ylabel(r"Base rate $p_0$")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.03, aspect=18)
    cb.set_label(r"False-positive rate at $\alpha$ = 0.05")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    save(fig, "fig_si_a5_calibration")



# =============================================================================
def fig_si_cluster_props() -> None:
    from matplotlib.lines import Line2D
    pr = pd.read_csv(V3 / "baselines_process_30seeds.csv")
    pr = pr[~pr.instance.str.startswith("HENYG")]
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv")
    med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS7]
    med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS7]
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)
    cp = Wp.index.str.split("_v").str[0]
    cb = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(st.SI_TEXTWIDTH, 2.7))
    for k, o in enumerate(OPTS7):
        pp = Wp[o].groupby(cp.values).mean().values
        pb = Wb[o].groupby(cb.values).mean().values
        xj = k - 0.17 + rng.normal(0, 0.03, len(pp))
        ax.scatter(xj, pp, s=9, c=st.PROCESS, alpha=0.7, linewidths=0, zorder=3)
        xj = k + 0.17 + rng.normal(0, 0.03, len(pb))
        ax.scatter(xj, pb, s=9, c=st.SYNTH_DARK, alpha=0.7, linewidths=0, zorder=3)
        ax.hlines(pp.mean(), k - 0.30, k - 0.04, color=st.PROCESS, lw=2.0, zorder=4)
        ax.hlines(pb.mean(), k + 0.04, k + 0.30, color=st.MUTED, lw=2.0, zorder=4)
    ax.set_xticks(range(len(OPTS7)))
    ax.set_xticklabels([st.OPT_LABEL[o] for o in OPTS7])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(OPTS7) - 0.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Win proportion per cluster")
    ax.grid(axis="y")
    handles = [Line2D([], [], ls="none", marker="o", ms=3.5, color=st.PROCESS),
               Line2D([], [], ls="none", marker="o", ms=3.5, color=st.SYNTH_DARK),
               Line2D([], [], color=st.INK, lw=2.0)]
    ax.legend(handles, ["ProcDes base case (19)", "BBOB function (24)", "Mean"],
              loc="lower right", ncol=3, handlelength=1.2, columnspacing=1.4,
              bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, "fig_si_cluster_props")


if __name__ == "__main__":
    print("Figuras v3:")
    fig_budget_restarts()
    fig_status_composition()
    fig_mapping_robustness()
    fig_three_suites()
    fig_si_a5_calibration()
    fig_si_cluster_props()
