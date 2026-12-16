"""Figura 2 del manuscrito (30 semillas, BBOB i1 a i5).

Tiene tres paneles: (a) cuotas de victoria con la
configuracion principal, (b) las mismas cuotas con PSO con reflexion y CMA-ES en
escala unitaria en ambas suites (la lectura conjunta de
run_sensitivity_extras.py), y (c) la brecha mediana por familia con la
configuracion principal.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import la1_style as st
st.apply()

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
OPT_ORDER = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
OPT_LABEL = st.OPT_LABEL


def win_fraction(df: pd.DataFrame) -> pd.Series:
    """Credito fraccional 1/k ante empates de mediana (auditoria 2026-08-01):
    idxmin acreditaba el empate al primero por orden de columnas."""
    import numpy as np
    med = df.groupby(["instance", "optimizer"])["best"].median().unstack()
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    W = W.div(W.sum(axis=1), axis=0)
    return W.mean(axis=0)


def family_gap(df: pd.DataFrame) -> pd.DataFrame:
    bk = df.groupby("instance")["best"].min()
    df = df.copy()
    df["gap"] = (df.best - df.instance.map(bk)) / df.instance.map(bk).abs().clip(lower=1e-12)
    return df.groupby(["domain", "optimizer"])["gap"].median().unstack()


def _bars(ax, wp, wb, legend):
    y = np.arange(len(OPT_ORDER))[::-1]
    h = 0.38
    ax.barh(y + h / 2, wb.values, height=h, color=st.SYNTH,
            label="BBOB (1,080 instances)", linewidth=0)
    ax.barh(y - h / 2, wp.values, height=h, color=st.PROCESS,
            label="Process design (164)", linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels([OPT_LABEL[o] for o in OPT_ORDER])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Instances won (%)")
    if legend:
        ax.legend(loc="lower right", handlelength=1.0)
    for yi, o in zip(y, OPT_ORDER):
        ax.text(wp[o] + 1.2, yi - h / 2, f"{wp[o]:.0f}", va="center",
                fontsize=7, color=st.PROCESS)
        ax.text(wb[o] + 1.2, yi + h / 2, f"{wb[o]:.0f}", va="center",
                fontsize=7, color=st.SYNTH_DARK)
    ax.set_xlim(0, 75)
    ax.set_xticks([0, 25, 50, 75])
    ax.spines["left"].set_visible(False)


def main() -> None:
    import run_sensitivity_extras as se          # mismas sustituciones que la Tabla 2

    proc = pd.read_csv(RESULTS / "v3" / "baselines_process_30seeds.csv")
    proc = proc[~proc.instance.str.startswith("HENYG")]
    bb = pd.read_csv(RESULTS / "v3" / "baselines_bbob5_30seeds.csv")

    wp = win_fraction(proc).reindex(OPT_ORDER).fillna(0) * 100
    wb = win_fraction(bb).reindex(OPT_ORDER).fillna(0) * 100
    jp, jb, _ = se.READINGS["joint_both"]
    wpj = win_fraction(jp).reindex(OPT_ORDER).fillna(0) * 100
    wbj = win_fraction(jb).reindex(OPT_ORDER).fillna(0) * 100

    fig = plt.figure(figsize=(st.TEXTWIDTH, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42,
                          wspace=0.14)

    # ---- Paneles a y b: cuotas de victoria, barras pareadas
    ax = fig.add_subplot(gs[0, 0])
    _bars(ax, wp, wb, legend=True)
    st.panel(ax, "a", "Main configuration")
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    _bars(ax2, wpj, wbj, legend=False)
    st.panel(ax2, "b", "PSO reflecting, CMA-ES unit-scaled")
    ax2.tick_params(axis="y", labelleft=False)

    # ---- Panel c: brecha mediana por familia y optimizador
    axb = fig.add_subplot(gs[1, :])
    fam_order = ["HEN", "STHE", "REACTOR", "FLASH", "BATCH", "COLUMN"]
    g = family_gap(proc).reindex(index=fam_order, columns=OPT_ORDER)
    data = g.to_numpy(float)
    im = axb.imshow(data, cmap=st.CMAP_SEQ, aspect="auto", vmin=0, vmax=0.6)
    axb.set_xticks(range(len(OPT_ORDER)))
    axb.set_xticklabels([OPT_LABEL[o].replace("Random search", "Random\nsearch") for o in OPT_ORDER])
    axb.set_yticks(range(len(fam_order)))
    axb.set_yticklabels(fam_order)
    axb.tick_params(length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)
    st.panel(axb, "c", "Median relative gap by family, main configuration")
    for i in range(len(fam_order)):
        best_j = int(np.nanargmin(data[i]))
        # El líder de cada fila se marca con un contorno blanco.
        axb.add_patch(plt.Rectangle((best_j - 0.47, i - 0.45), 0.94, 0.9,
                                    fill=False, ec="white", lw=1.4))
        for j in range(len(OPT_ORDER)):
            v = data[i, j]
            if np.isfinite(v):
                # brechas de 1e-5 a 1e-7 se leerían "0.00" e insinuarían un
                # empate que no existe; por eso "<0.01"
                txt = "<0.01" if v < 0.005 else f"{v:.2f}"
                axb.text(j, i, txt, ha="center", va="center", fontsize=7,
                         color="white" if v < 0.28 else "black")
    cbar = fig.colorbar(im, ax=axb, fraction=0.025, pad=0.015, extend="max",
                        aspect=18)
    cbar.set_label("Median relative gap")
    cbar.outline.set_visible(False)
    cbar.set_ticks([0, 0.2, 0.4, 0.6])

    st.save_fig(fig, "fig3_ranking_inversion_v3", FIGURES)
    print("Figura 2 escrita.")
    print("\nPanel A — % instancias ganadas (configuracion principal):")
    for o in OPT_ORDER:
        print(f"  {OPT_LABEL[o]:12s} proceso {wp[o]:5.1f}   BBOB {wb[o]:5.1f}")
    print("\nPanel B — % instancias ganadas (lectura conjunta, ambas suites):")
    for o in OPT_ORDER:
        print(f"  {OPT_LABEL[o]:12s} proceso {wpj[o]:5.1f}   BBOB {wbj[o]:5.1f}")


if __name__ == "__main__":
    main()
