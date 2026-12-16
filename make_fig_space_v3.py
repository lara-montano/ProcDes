"""Instance space (fig:space) restilizado con el sistema de diseño del articulo.

Lee la proyeccion CONGELADA (`results/instance_space_projection.csv`) — no
recomputa nada; solo cambia la presentacion: paleta de familias de la1_style,
BBOB en gris neutro, cascos convexos por familia (como declara el caption del
manuscrito), sin etiquetas por instancia. La varianza explicada de los ejes sale de
`results/instance_space_summary.json`.

Uso:  ~/.venvs/la1/bin/python make_fig_space_v3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

import la1_style as st
st.apply()

HERE = Path(__file__).resolve().parent
FAMS = ["HEN", "STHE", "COLUMN", "REACTOR", "FLASH", "BATCH"]
LABEL = {"HEN": "HEN (heat-exchanger networks)",
         "STHE": "STHE (shell-and-tube)",
         "COLUMN": "COLUMN (short-cut distillation)",
         "REACTOR": "REACTOR (CSTR trains)",
         "FLASH": "FLASH (flash cascades)",
         "BATCH": "BATCH (temperature profiles)"}


# posicion del rotulo de cada familia, junto a su casco convexo
TAG = {"HEN": (-4.55, 1.30, "center"), "STHE": (-1.05, -1.45, "center"),
       "COLUMN": (6.45, -1.45, "center"), "REACTOR": (4.30, 2.35, "center"),
       "FLASH": (2.30, 5.55, "left"), "BATCH": (-2.70, 7.65, "left")}


def main() -> None:
    import matplotlib.patheffects as pe
    M = pd.read_csv(HERE / "results" / "instance_space_projection.csv")
    var = json.loads((HERE / "results" / "instance_space_summary.json").read_text())["explained_var_pc1_pc2"]
    fig, ax = plt.subplots(figsize=(st.TEXTWIDTH, 3.75))
    bb = M[M.domain == "BBOB"]
    ax.scatter(bb.PC1, bb.PC2, c=st.SYNTH, s=6, linewidths=0,
               label="BBOB instances (24 functions, 9 dimensions)", zorder=1)
    for f in FAMS:
        sub = M[M.domain == f]
        pts = sub[["PC1", "PC2"]].to_numpy()
        if len(pts) >= 3:
            hull = ConvexHull(pts)
            poly = pts[hull.vertices]
            ax.plot(np.append(poly[:, 0], poly[0, 0]),
                    np.append(poly[:, 1], poly[0, 1]),
                    color=st.FAM[f], lw=0.6, zorder=2)
        ax.scatter(pts[:, 0], pts[:, 1], c=st.FAM[f], s=9, linewidths=0.3,
                   edgecolors="white", zorder=3)
        x, y, ha = TAG[f]
        ax.text(x, y, f, fontsize=7.5, fontweight="semibold", color=st.FAM[f], ha=ha,
                va="center", zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_xlabel(f"PC1 ({var[0]:.0%} of the variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.0%} of the variance)")
    ax.set_xlim(-5.8, 8.4)
    ax.legend(loc="lower right", handletextpad=0.2, markerscale=1.6, borderaxespad=0.1)
    fig.tight_layout()
    st.save_fig(fig, "instance_space_v3", HERE / "figures")


if __name__ == "__main__":
    main()
