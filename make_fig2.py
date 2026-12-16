"""Figura 2 — el instance space, en version publicable.

`run_instance_space.py` deja un grafico de diagnostico: etiqueta las 168 instancias
una por una, en espanol, y la leyenda dice "24 funciones" cuando hay 216 puntos de
BBOB (24 funciones x 9 dimensiones). Sirve para depurar y no para publicar.

Esta figura se reconstruye desde `results/instance_space_projection.csv`, asi que
no hay que re-correr la proyeccion (~55 min) para retocarla.

Decisiones de diseno, todas por legibilidad:
  - sin etiquetas por instancia: se rotula el CENTROIDE de cada familia
  - envolvente convexa tenue por familia, para que se vea la extension del cumulo
    sin depender del color de cada punto
  - BBOB en gris al fondo, con su conteo correcto en la leyenda
  - paleta segura para daltonismo, marcadores distintos ademas del color

Uso:  ~/.venvs/la1/bin/python make_fig2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

# color, marcador, etiqueta
STYLE = {
    "HEN":     ("#0072B2", "^", "HEN (heat-exchanger networks)"),
    "STHE":    ("#E69F00", "s", "STHE (shell-and-tube exchangers)"),
    "COLUMN":  ("#7B3294", "D", "COLUMN (short-cut distillation)"),
    "REACTOR": ("#009E73", "P", "REACTOR (non-isothermal CSTR train)"),
    "FLASH":   ("#CC79A7", "v", "FLASH (flash cascade)"),
    "BATCH":   ("#4DAF4A", "*", "BATCH (batch temperature profile)"),
}


def main() -> None:
    df = pd.read_csv(RESULTS / "instance_space_projection.csv")
    summ = json.loads((RESULTS / "instance_space_summary.json").read_text())
    v1, v2 = summ["explained_var_pc1_pc2"]

    bb = df[df.domain == "BBOB"]
    proc = df[df.domain != "BBOB"]
    n_bbob_fn = bb.instance.str.extract(r"(f\d+)")[0].nunique()
    n_bbob_d = bb.d.nunique()

    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    ax.scatter(bb.PC1, bb.PC2, s=16, c="#c8c8c8", marker="o", linewidths=0,
               zorder=1, label=f"BBOB ($n={len(bb)}$: {n_bbob_fn} functions "
                               rf"$\times$ {n_bbob_d} dimensions)")

    for fam, (color, marker, label) in STYLE.items():
        g = proc[proc.domain == fam]
        if g.empty:
            continue
        P = g[["PC1", "PC2"]].to_numpy(float)
        # envolvente: solo si hay area (>=3 puntos no colineales)
        if len(P) >= 3:
            try:
                h = ConvexHull(P)
                ax.fill(P[h.vertices, 0], P[h.vertices, 1], color=color,
                        alpha=0.10, zorder=2, linewidth=0)
            except Exception:
                pass
        ax.scatter(P[:, 0], P[:, 1], s=46 if marker != "*" else 78, c=color,
                   marker=marker, edgecolors="k", linewidths=0.4, zorder=3,
                   label=f"{label}  ($n={len(g)}$)")
        cx, cy = P[:, 0].mean(), P[:, 1].mean()
        ax.annotate(fam, (cx, cy), fontsize=10, fontweight="bold",
                    color="k", zorder=5, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white",
                              ec=color, lw=1.0, alpha=0.85))

    ax.set_xlabel(f"PC1 ({v1:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({v2:.0%} of variance)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower left", frameon=True, framealpha=0.92,
              borderpad=0.6, labelspacing=0.5)

    fig.savefig(FIGURES / "instance_space.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "instance_space.png", bbox_inches="tight", dpi=150)
    print(f"Figura 2 escrita. proceso={len(proc)}  BBOB={len(bb)}  "
          f"PC1={v1:.1%} PC2={v2:.1%}")
    print("Extension de cada familia (desviacion estandar en PC1, PC2):")
    for fam in STYLE:
        g = proc[proc.domain == fam]
        if not g.empty:
            print(f"  {fam:8s} n={len(g):3d}  sd(PC1)={g.PC1.std():5.2f}  "
                  f"sd(PC2)={g.PC2.std():5.2f}")


if __name__ == "__main__":
    main()
