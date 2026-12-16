"""Figura 3 — la figura central del paper: el ranking de optimizadores se invierte
entre BBOB y diseno de procesos.

Panel A: fraccion de instancias donde cada optimizador gana, BBOB vs proceso.
Panel B: brecha relativa mediana por familia (heatmap), para mostrar que no hay
         un ganador unico.

Datos: results/baselines.csv (168 proceso) + results/baselines_bbob.csv (216 BBOB).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
OPT_ORDER = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
OPT_LABEL = {"PSO": "PSO", "CMA-ES": "CMA-ES", "DE": "DE", "SA": "SA",
             "GA": "GA", "NelderMead": "Nelder–Mead", "random": "random"}


def win_fraction(df: pd.DataFrame) -> pd.Series:
    med = df.groupby(["instance", "optimizer"])["best"].median().unstack()
    winner = med.idxmin(axis=1)
    return winner.value_counts(normalize=True)


def family_gap(df: pd.DataFrame) -> pd.DataFrame:
    bk = df.groupby("instance")["best"].min()
    df = df.copy()
    df["gap"] = (df.best - df.instance.map(bk)) / df.instance.map(bk).abs().clip(lower=1e-12)
    return df.groupby(["domain", "optimizer"])["gap"].median().unstack()


def main() -> None:
    proc = pd.read_csv(RESULTS / "baselines.csv")
    bb = pd.read_csv(RESULTS / "baselines_bbob.csv")

    wp = win_fraction(proc).reindex(OPT_ORDER).fillna(0) * 100
    wb = win_fraction(bb).reindex(OPT_ORDER).fillna(0) * 100

    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.32)

    # ---- Panel A: win fraction, paired bars
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(OPT_ORDER))[::-1]
    h = 0.38
    ax.barh(y + h / 2, wb.values, height=h, color="#bdbdbd",
            label="BBOB (n=216)", edgecolor="k", linewidth=0.4)
    ax.barh(y - h / 2, wp.values, height=h, color="#2c7fb8",
            label="Process design (n=168)", edgecolor="k", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([OPT_LABEL[o] for o in OPT_ORDER])
    ax.set_xlabel("Instances won (%)")
    ax.set_title("(a) The ranking does not transfer", fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    for yi, o in zip(y, OPT_ORDER):
        ax.text(wp[o] + 1.5, yi - h / 2, f"{wp[o]:.0f}", va="center", fontsize=7.5, color="#2c7fb8")
        ax.text(wb[o] + 1.5, yi + h / 2, f"{wb[o]:.0f}", va="center", fontsize=7.5, color="#666")
    ax.set_xlim(0, max(wb.max(), wp.max()) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)

    # ---- Panel B: family x optimizer gap heatmap
    axb = fig.add_subplot(gs[0, 1])
    fam_order = ["HEN", "STHE", "REACTOR", "FLASH", "BATCH", "COLUMN"]
    g = family_gap(proc).reindex(index=fam_order, columns=OPT_ORDER)
    data = g.to_numpy(float)
    im = axb.imshow(data, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=0.6)
    axb.set_xticks(range(len(OPT_ORDER)))
    axb.set_xticklabels([OPT_LABEL[o] for o in OPT_ORDER], rotation=30, ha="right")
    axb.set_yticks(range(len(fam_order)))
    axb.set_yticklabels(fam_order)
    axb.set_title("(b) No single best: median gap by family", fontsize=11, loc="left")
    for i in range(len(fam_order)):
        best_j = int(np.nanargmin(data[i]))
        for j in range(len(OPT_ORDER)):
            v = data[i, j]
            if np.isfinite(v):
                # varias familias tienen brechas del orden de 1e-5 a 1e-7 que
                # redondeadas a dos decimales se leerian todas como "0.00" e
                # insinuarian un empate que no existe; el negrita SI distingue,
                # asi que el formato tiene que dejar claro que son distintas
                txt = "<0.01" if v < 0.005 else f"{v:.2f}"
                weight = "bold" if j == best_j else "normal"
                axb.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                         fontweight=weight,
                         color="k" if v < 0.4 else "w")
    cbar = fig.colorbar(im, ax=axb, fraction=0.046, pad=0.03)
    cbar.set_label("median relative gap to best", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(FIGURES / "fig3_ranking_inversion.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig3_ranking_inversion.png", bbox_inches="tight", dpi=150)
    print("Figura 3 escrita.")
    print("\nPanel A — % instancias ganadas:")
    for o in OPT_ORDER:
        print(f"  {OPT_LABEL[o]:12s} proceso {wp[o]:5.1f}   BBOB {wb[o]:5.1f}")


if __name__ == "__main__":
    main()
