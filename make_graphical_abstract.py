"""Graphical abstract — un solo panel ancho, números desde los artefactos.

Elsevier pide un panel único legible a unos 13 x 5 cm (531 x 1328 px mínimo a
300 dpi). Mensaje: la cuota de proceso de los dos optimizadores líderes depende
de dos elecciones de implementación que casi no mueven la cuota en BBOB. Para
CMA-ES y PSO se dibuja, en cada suite, una flecha de la configuración principal
(círculo vacío) a la lectura conjunta con CMA-ES en escala unitaria y PSO con
reflexión (círculo lleno), leídas de sensitivity_extras.json.

Desde el 2026-12-15 sigue la identidad del artículo (la1_style): ProcDes en
azul, BBOB en gris, letra de 8 pt como mínimo.

Uso:  ~/.venvs/la1/bin/python make_graphical_abstract.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import la1_style as st

HERE = Path(__file__).resolve().parent

st.apply()


def main() -> None:
    X = json.loads((HERE / "results" / "v3" / "sensitivity_extras.json").read_text())["readings"]
    main_, joint = X["stored"], X["joint_both"]
    rows = []                                   # (rótulo, principal, cambiada, color)
    for opt in ("CMA-ES", "PSO"):
        for key, name, col in (("share_process", "ProcDes", st.PROCESS),
                               ("share_bbob", "BBOB", st.SYNTH_DARK)):
            rows.append((f"{opt} on {name}", 100 * main_[key][opt],
                         100 * joint[key][opt], col))
    ys = [3.6, 2.6, 1.0, 0.0]                   # dos grupos: CMA-ES arriba, PSO abajo

    cm = 1 / 2.54
    fig = plt.figure(figsize=(13.2 * cm, 5.2 * cm))
    ax = fig.add_axes((0.20, 0.17, 0.77, 0.56))
    for (lab, a, b, col), y in zip(rows, ys):
        if abs(b - a) >= 2.0:                   # sin flecha si casi no se mueve
            ax.annotate("", xy=(b, y), xytext=(a, y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3,
                                        mutation_scale=8, shrinkA=3.5, shrinkB=3.5))
        ax.plot([a], [y], "o", ms=5.5, mfc="white", mec=col, mew=1.3, zorder=4)
        ax.plot([b], [y], "o", ms=5.5, color=col, zorder=5)
        ax.annotate(f"{a:.1f} → {b:.1f}", xy=(max(a, b), y), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=8,
                    color=st.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 4.2)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Instances won [%]", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")

    fig.text(0.015, 0.965, "Two implementation choices move the standings on process "
             "design, hardly on BBOB", ha="left", va="top", fontsize=9,
             fontweight="semibold")
    handles = [Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=st.INK,
                      mew=1.2),
               Line2D([], [], ls="none", marker="o", ms=5.5, color=st.INK)]
    fig.legend(handles, ["Main configuration",
                         "CMA-ES with unit scaling, PSO with reflection"],
               loc="upper left", bbox_to_anchor=(0.005, 0.86), ncol=2, fontsize=8,
               handletextpad=0.3, columnspacing=1.2)
    st.save_fig(fig, "graphical_abstract", HERE / "figures")


if __name__ == "__main__":
    main()
