"""Sistema de diseño de las figuras de LA1 — una sola fuente de verdad.

Desde el 2026-12-15 las figuras siguen la identidad visual del autor:
Source Sans 3, texto negro, ejes finos, Okabe-Ito para datos y cividis para
mapas. Se dibujan al ancho con que entran en la página (360 pt = 4.98 in en
el texto, elsarticle preprint, 11 pt; 6.45 in en el SI, carta con márgenes de
2.6 cm), de modo que los 8 pt de la figura son 8 pt en la página.
Si el estilo `identidad` de matplotlib está instalado se usa tal cual; si no
(por ejemplo, en el paquete liberado), se aplican aquí los mismos valores.

Semántica de color, fija en TODO el artículo (Okabe-Ito, apta para
daltónicos):

  Suites      proceso #0072B2, BBOB #BFBFBF, BBOB-constrained #E69F00
  Familias    HEN #0072B2, STHE #D55E00, COLUMN #009E73, REACTOR #56B4E9,
              FLASH #CC79A7, BATCH #E69F00 (solo en figuras por familia)
  Optimiz.    PSO #0072B2, CMA-ES #D55E00, DE #009E73, SA #56B4E9,
              GA #CC79A7, Nelder-Mead #595959; IPOP y BIPOP, en el color de
              CMA-ES con línea discontinua
  Estado      limpio #0072B2, especificación violada #BFBFBF,
              marcado #C0143C, restricción oculta #000000

Reglas: un solo mapa secuencial (cividis); sin marcos de leyenda; títulos de
panel a la izquierda con la letra entre paréntesis; rejilla tenue solo en el
eje que se lee. PDF vectorial con fuentes TrueType y PNG a 300 dpi, o menos
si hace falta para que el lado largo no pase de 1800 px.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

INK = "#000000"
MUTED = "#595959"            # texto secundario
GREY_AX = MUTED              # nombre anterior, para scripts del SI
RULE = "#BFBFBF"             # rejilla y filetes
PRUSSIA = "#003153"          # estructura (diagramas)
CARMINE = "#C0143C"          # alerta

PROCESS = "#0072B2"          # suite de proceso
SYNTH = "#BFBFBF"            # BBOB irrestricta
SYNTH_DARK = "#8C8C8C"       # texto sobre gris
CONSTR = "#E69F00"           # BBOB-constrained

OPT = {"PSO": "#0072B2", "CMA-ES": "#D55E00", "IPOP": "#D55E00",
       "BIPOP": "#D55E00", "DE": "#009E73", "SA": "#56B4E9",
       "GA": "#CC79A7", "NelderMead": "#595959", "random": "#BFBFBF"}
OPT_LS = {"PSO": "-", "CMA-ES": "-", "IPOP": (0, (4, 2)), "BIPOP": (0, (4, 2)),
          "DE": "-", "SA": "-", "GA": "-", "NelderMead": "-", "random": "-"}
OPT_LABEL = {"PSO": "PSO", "CMA-ES": "CMA-ES", "DE": "DE", "SA": "SA",
             "GA": "GA", "NelderMead": "Nelder-Mead", "random": "Random search",
             "IPOP": "IPOP-CMA-ES", "BIPOP": "BIPOP-CMA-ES"}

FAM = {"HEN": "#0072B2", "STHE": "#D55E00", "COLUMN": "#009E73",
       "REACTOR": "#56B4E9", "FLASH": "#CC79A7", "BATCH": "#E69F00"}

STATUS = {"clean": "#0072B2", "spec": "#BFBFBF",
          "flagged": "#C0143C", "hidden": "#000000"}
STATUS_LABEL = {"clean": "Clean", "spec": "Specification violated",
                "flagged": "Flagged", "hidden": "Hidden constraint"}

CMAP_SEQ = "cividis"         # único mapa secuencial del artículo

TEXTWIDTH = 360 / 72.27      # pulgadas: ancho del texto en el manuscrito
SI_TEXTWIDTH = 8.5 - 2 * 2.6 / 2.54   # pulgadas: ancho del texto del SI (carta, márgenes de 2.6 cm)

_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "Helvetica Neue",
                        "Arial", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Source Sans 3",
    "mathtext.it": "Source Sans 3:italic",
    "mathtext.bf": "Source Sans 3:bold",
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titlelocation": "left",
    "axes.titleweight": "semibold",
    "axes.titlepad": 5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "grid.linewidth": 0.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "patch.linewidth": 0.6,
    "image.cmap": CMAP_SEQ,
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply() -> None:
    """Estilo del artículo; llamar antes de crear cualquier figura."""
    import matplotlib.pyplot as plt
    try:
        plt.style.use("identidad")
    except OSError:
        pass
    matplotlib.rcParams.update(_RC)


def panel(ax, letter: str, title: str) -> None:
    """Título de panel: «(a) Texto», a la izquierda."""
    ax.set_title(f"({letter}) {title}", loc="left")


def save_fig(fig, stem: str, outdir: Path | None = None) -> None:
    out = outdir or (Path(__file__).resolve().parent / "figures")
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    # PNG de inspección: lado largo <= 1800 px (convención del workspace)
    dpi = min(300, int(1780 / max(fig.get_size_inches())))
    fig.savefig(out / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  {stem}.pdf/.png")
