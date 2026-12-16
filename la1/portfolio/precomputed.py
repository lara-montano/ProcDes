"""Instancias construidas sobre muestreos que ya existen en el workspace.

No cuestan una sola corrida nueva de simulador: el DoE ya se pago en el proyecto
de origen. Sirven de piloto para depurar el pipeline antes de gastar Aspen.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..instance import EvalResult, Status

WORKSPACE = Path(__file__).resolve().parents[3]
DA1 = WORKSPACE / "_archivado" / "2026_DA1_DRO_electrified_distillation"  # archivado 2026-10-31


@dataclass
class PrecomputedInstance:
    """Instancia cuyo espacio ya fue muestreado y guardado en CSV.

    `evaluate` no recibe X: el pool es fijo. El muestreo se hace tomando
    subconjuntos del pool (ver sampling.subsample_pool).
    """

    name: str
    domain: str
    var_names: tuple[str, ...]
    source: str
    X: np.ndarray
    y: np.ndarray
    status: np.ndarray
    seconds: np.ndarray
    var_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.var_types:
            self.var_types = ("cont",) * self.X.shape[1]

    @property
    def d(self) -> int:
        return self.X.shape[1]

    @property
    def bounds(self) -> np.ndarray:
        return np.column_stack([self.X.min(axis=0), self.X.max(axis=0)])

    @property
    def n_pool(self) -> int:
        return self.X.shape[0]

    def result(self, idx: np.ndarray | None = None) -> EvalResult:
        sl = slice(None) if idx is None else idx
        return EvalResult(self.y[sl], self.status[sl], self.seconds[sl])


def _load_tac_module():
    """Importa el modulo de costos de DA1 sin copiarlo (fuente unica de verdad)."""
    scripts = DA1 / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import tac  # type: ignore

    return tac


def load_da1(csv: Path | None = None) -> PrecomputedInstance:
    """C3 splitter con recompresion mecanica de vapor (DA1).

    Diseno: presion de descarga del compresor, presion de columna, subenfriamiento.
    Incertidumbre de alimentacion: fraccion de propileno, de ligeros, y caudal.
    Se tratan juntas como el espacio muestreado, que es lo que el DoE recorrio.

    Objetivo: TAC [USD/h] calculado con `scripts/tac.py` de DA1.

    Taxonomia de status (precedencia: acantilado > bandera > spec > OK):
      NO_CONVERGE  dT_loop <= 0: el lazo reboiler-condensador no existe
                   termodinamicamente y el diseno no tiene objetivo. Es la
                   restriccion oculta genuina de esta instancia.
      FLAGGED      Aspen devolvio resultados con advertencia o error (uosstat2
                   9 o 10, equivalente a per_error != 0).
      SPEC         diseno limpio que no cumple la pureza objetivo.
    """
    tac = _load_tac_module()
    csv = csv or DA1 / "exports" / "sobol_dataset_v2.csv"
    df = pd.read_csv(csv)

    design = ("P_disch", "P_col", "T_subcool",
              "feed_x_propene", "feed_x_light", "feed_flow")
    kpi_cols = ("w_comp", "q_reb", "q_cond", "comp_Tout_C",
                "T_bottom_C", "T_top_C", "dT_loop_C",
                "d_flow_kmolh", "b_flow_kmolh")

    X = df[list(design)].to_numpy(dtype=float)
    n = len(df)
    y = np.full(n, np.nan)
    status = np.full(n, Status.OK, dtype=int)

    cliff = df["dT_loop_C"].to_numpy(dtype=float) <= 0.0
    flagged = df["uosstat2"].to_numpy(dtype=int) != 8
    spec = ~df["feasible_strict"].to_numpy(dtype=bool)

    for i in range(n):
        if cliff[i]:
            continue  # sin objetivo: restriccion oculta
        kpis = {c: float(df.at[i, c]) for c in kpi_cols}
        params = {c: float(df.at[i, c]) for c in design if c != "feed_x_light"}
        try:
            r = tac.compute_tac(kpis, params)
            val = float(r["tac_USD_per_h"])
            y[i] = val if np.isfinite(val) and val > 0 else np.nan
        except Exception:
            y[i] = np.nan

    status[cliff] = Status.NO_CONVERGE
    status[~cliff & flagged] = Status.FLAGGED
    status[~cliff & ~flagged & spec] = Status.SPEC
    # los puntos sin objetivo por fallo del calculo de costos tambien son ocultos
    status[~np.isfinite(y)] = Status.NO_CONVERGE

    return PrecomputedInstance(
        name="DA1_C3_MVR",
        domain="FLOWSHEET",
        var_names=design,
        source="2026_DA1_DRO_electrified_distillation/exports/sobol_dataset_v2.csv "
               "(Sobol n=1024, Aspen Plus V14, TAC via scripts/tac.py)",
        X=X,
        y=y,
        status=status,
        seconds=df["elapsed_s"].to_numpy(dtype=float),
    )
