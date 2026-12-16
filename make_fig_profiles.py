"""Figura de perfiles de desempeno.

Sigue la1_style.py, que desde el 2026-12-15 aplica la identidad visual del autor.

Lee results/v3/performance_profiles.json (run_performance_profiles.py) y dibuja cuatro
paneles: suite de proceso y BBOB, en la configuracion principal y con los dos cambios
(PSO con reflexion y CMA-ES en escala unitaria en ambas suites). Ningun numero se
calcula aqui.

Salida: figures/fig_performance_profiles.pdf y .png (dpi 150)
Uso:    ~/.venvs/la1/bin/python make_fig_profiles.py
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
SRC = HERE / "results" / "v3" / "performance_profiles.json"
SHOWN = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead"]
LABEL = {"NelderMead": "Nelder-Mead"}
STYLE = {"PSO": ("-", 1.6), "CMA-ES": ("-", 1.6), "DE": ((0, (4, 1.5)), 1.1),
         "SA": ((0, (1, 1.2)), 1.2), "GA": ((0, (4, 1.2, 1, 1.2)), 1.1),
         "NelderMead": ((0, (7, 1.5)), 1.0)}
XLIM = {"process": (1e-6, 1e2), "bbob": (1e-6, 1e12)}
XTICKS = {"process": [1e-6, 1e-4, 1e-2, 1e0, 1e2],
          "bbob": [1e-6, 1e-3, 1e0, 1e3, 1e6, 1e9, 1e12]}
XLABEL = {"process": r"Tolerance $\varepsilon$ on cost",
          "bbob": r"Tolerance $\varepsilon$ on precision $f-f_{\mathrm{opt}}$"}
TITLE = {("stored", "process"): ("a", "Process design, main configuration"),
         ("stored", "bbob"): ("b", "BBOB, main configuration"),
         ("joint_both", "process"): ("c", "Process design, both changes"),
         ("joint_both", "bbob"): ("d", "BBOB, both changes")}


def main() -> None:
    D = json.loads(SRC.read_text())
    grid = 10.0 ** np.array(D["eps_exponentes"])
    fig, axes = plt.subplots(2, 2, figsize=(st.TEXTWIDTH, 4.1), sharey=True)
    for i, cfg in enumerate(("stored", "joint_both")):
        for j, suite in enumerate(("process", "bbob")):
            ax = axes[i, j]
            prof = D["configuraciones"][cfg][suite]["perfil"]
            for s in SHOWN:
                ls, lw = STYLE[s]
                ax.step(grid, prof[s], where="post", color=st.OPT[s], ls=ls, lw=lw,
                        label=LABEL.get(s, s), zorder=3 if s in ("PSO", "CMA-ES") else 2)
            ax.set_xscale("log")
            ax.set_xlim(*XLIM[suite])
            ax.set_xticks(XTICKS[suite])
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.grid(axis="y")
            if suite == "process":
                ax.axvline(0.1, color=st.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
                ax.text(0.1 * 1.3, 0.03, r"$\varepsilon=0.1$", fontsize=7, color=st.MUTED)
            st.panel(ax, *TITLE[(cfg, suite)])
            if i == 1:
                ax.set_xlabel(XLABEL[suite])
            if j == 0:
                ax.set_ylabel("Fraction of instances")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.4, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.2, w_pad=1.0)
    st.save_fig(fig, "fig_performance_profiles", HERE / "figures")


if __name__ == "__main__":
    main()
