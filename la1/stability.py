"""Protocolo de estabilidad de features y compuerta de decision.

Umbrales PRE-DECLARADOS el 2026-07-24, antes de correr nada (ejecucion_fase1.md
seccion 6). Cambiarlos despues de ver resultados invalida la compuerta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import is_scale_invariant

CV_THRESHOLD = 0.20        # feature estable si CV <= 0.20 entre replicas
GATE_GO = 0.60             # >= 60% de features estables -> GO
GATE_REDUCED = 0.40        # 40-60% -> alcance reducido; < 40% -> STOP


def dispersion_table(long: pd.DataFrame) -> pd.DataFrame:
    """Resume replicas -> una fila por (instancia, presupuesto, feature).

    `long` debe traer columnas: instance, budget, rep, feature, value.

    Se reporta CV (sd/|media|) y ademas IQR/|mediana| como alternativa robusta,
    porque varias features ELA tienen distribuciones sesgadas y el CV solo puede
    exagerar la inestabilidad.
    """
    g = long.groupby(["instance", "budget", "feature"])["value"]
    out = g.agg(mean="mean", sd="std", median="median",
                q1=lambda s: s.quantile(0.25),
                q3=lambda s: s.quantile(0.75),
                n_finite=lambda s: int(np.isfinite(s).sum())).reset_index()

    denom = out["mean"].abs().replace(0.0, np.nan)
    out["cv"] = out["sd"] / denom
    rdenom = out["median"].abs().replace(0.0, np.nan)
    out["iqr_ratio"] = (out["q3"] - out["q1"]) / rdenom

    # Una feature constante entre replicas es perfectamente estable, no indefinida.
    const = out["sd"].fillna(0.0) < 1e-12
    out.loc[const, ["cv", "iqr_ratio"]] = 0.0

    out["stable"] = out["cv"] <= CV_THRESHOLD
    out.loc[~np.isfinite(out["cv"]), "stable"] = False
    return out


MIN_COVERAGE = 0.80        # fraccion de instancias donde la feature debe existir
MIN_STABILITY = 0.80       # fraccion de esas instancias donde debe ser estable


def usable_features(at_work: pd.DataFrame, n_instances: int) -> pd.DataFrame:
    """Features admisibles al instance space: cobertura Y estabilidad.

    La cobertura NO es opcional. Filtrar solo por estabilidad admite features que
    existen en una sola instancia y ahi resultan estables: la media de `stable`
    se calcula sobre las filas presentes, asi que una feature con cobertura 1/7 y
    CV bajo puntua 100 %. En la corrida del 2026-07-24 eso colaba
    `ela_meta.{lin,quad}_w_interact.adj_r2`, computables solo en HEN_2H2C a
    n=512. Una feature ausente en seis de siete instancias no puede ser una
    coordenada del instance space por buena que sea donde existe.
    """
    cov = at_work.groupby("feature")["instance"].nunique() / n_instances
    stab = at_work.groupby("feature")["stable"].mean()
    tab = pd.DataFrame({"coverage": cov, "stability": stab})
    tab["scale_invariant"] = [is_scale_invariant(f) for f in tab.index]
    tab["usable"] = ((tab["coverage"] >= MIN_COVERAGE)
                     & (tab["stability"] >= MIN_STABILITY)
                     & tab["scale_invariant"])
    return tab.sort_values(["usable", "coverage", "stability"], ascending=False)


def gate(disp: pd.DataFrame, budget: int) -> dict:
    """Aplica la compuerta de la semana 1 a un presupuesto dado."""
    sub = disp[disp["budget"] == budget]
    frac = float(sub["stable"].mean()) if len(sub) else float("nan")
    if frac >= GATE_GO:
        decision = "GO"
    elif frac >= GATE_REDUCED:
        decision = "GO_ALCANCE_REDUCIDO"
    else:
        decision = "STOP"
    return {
        "budget": budget,
        "n_features": int(len(sub)),
        "n_stable": int(sub["stable"].sum()),
        "frac_stable": frac,
        "decision": decision,
    }
