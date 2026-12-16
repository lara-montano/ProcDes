"""Figura del SI: continuidad de las correlaciones de Taborek (menor m8, 2026-11-21).

Sigue la1_style.py, que desde el 2026-12-15 aplica la identidad visual del autor.

Lee results/v3/taborek_continuity.json (run_taborek_continuity.py) y dibuja j (Colburn) del
arreglo a 45 grados y f (friccion del banco ideal) del arreglo a 90 grados contra Re_s, con
los coeficientes del modelo y con los impresos en las compilaciones. Ningun numero se
calcula aqui.

Desde el 2026-12-15 se dibuja al ancho del texto del SI (la1_style.SI_TEXTWIDTH): el
evaluador en azul continuo y los coeficientes impresos en carmín discontinuo.

Salida: figures/fig_si_taborek.pdf y .png
Uso:    ~/.venvs/la1/bin/python make_fig_si_taborek.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import la1_style as st
st.apply()

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "v3" / "taborek_continuity.json"
PANELS = [("j45", (10, 100), "Colburn factor $j$, 45° layout",
           "Evaluator, $a_1$ = 1.498", "Printed, $a_1$ = 0.498", "$j$"),
          ("f90", (1e3, 1e4), "Friction factor $f$, 90° layout",
           "Evaluator, $b_2$ = +0.022", "Printed, $b_2$ = 0.220", "$f$")]


def main() -> None:
    D = json.loads(SRC.read_text())
    Re = np.array(D["Re"])
    fig, axes = plt.subplots(1, 2, figsize=(st.SI_TEXTWIDTH, 2.5))
    for ax, letter, (key, (lo, hi), title, lab_m, lab_p, ylab) in zip(axes, "ab", PANELS):
        model, printed = np.array(D[key]["modelo"]), np.array(D[key]["impreso"])
        band = (Re > lo) & (Re <= hi)
        for edge in (10, 100, 1e3, 1e4):          # bordes de banda de Taborek
            ax.axvline(edge, color=st.RULE, lw=0.5, zorder=1)
        ax.loglog(Re, model, color=st.PROCESS, lw=1.4, label=lab_m, zorder=3)
        ax.loglog(Re[band], printed[band], color=st.CARMINE, lw=1.4, ls=(0, (4, 2)),
                  label=lab_p, zorder=4)
        ax.set_xlim(1, 1e5)
        ax.set_xlabel(r"Shell-side Reynolds number $\mathrm{Re}_s$")
        ax.set_ylabel(ylab)
        st.panel(ax, letter, title)
        # fondo blanco sin borde: tapa los bordes de banda detrás del texto
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none",
                  framealpha=1.0)
    fig.tight_layout(w_pad=1.6)
    st.save_fig(fig, "fig_si_taborek", HERE / "figures")


if __name__ == "__main__":
    main()
