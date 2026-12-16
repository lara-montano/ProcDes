"""Contrato uniforme de instancia para LA1.

Toda instancia del portafolio expone la misma interfaz, de modo que el pipeline
(muestreo -> features -> estabilidad -> instance space) no sepa si detras hay un
MILP de HEN en Python o un flowsheet de Aspen.

El campo `status` de cuatro niveles es la contribucion de dominio del paper: la
literatura de optimizacion basada en simulacion colapsa todos los modos de fallo
en un solo cubo llamado "infeasible", y en los datos del workspace se distinguen
al menos cuatro situaciones con costos y consecuencias distintas.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

import numpy as np


class Status(IntEnum):
    """Desenlace de una evaluacion.

    OK          la evaluacion produjo un objetivo utilizable y limpio.
    NO_CONVERGE el simulador (o el solver interno) no entrego resultado: es la
                restriccion oculta en el sentido NUSH de Le Digabel & Wild (2015).
    FLAGGED     hubo resultado, pero el simulador levanto bandera de error o
                advertencia. La literatura suele ignorar esta categoria.
    SPEC        resultado limpio que viola una especificacion de producto. NO es
                restriccion oculta: es cuantificable y conocida a priori.
    """

    OK = 0
    NO_CONVERGE = 1
    FLAGGED = 2
    SPEC = 3


@dataclass(frozen=True)
class EvalResult:
    y: np.ndarray        # (n,) objetivo; NaN donde no hay valor utilizable
    status: np.ndarray   # (n,) valores de Status
    seconds: np.ndarray  # (n,) costo real por evaluacion, NaN si no se midio

    def __post_init__(self) -> None:
        n = len(self.y)
        if not (len(self.status) == len(self.seconds) == n):
            raise ValueError("y, status y seconds deben tener el mismo largo")

    @property
    def viable(self) -> np.ndarray:
        """Mascara de puntos con objetivo utilizable.

        Viabilidad = existe y finito. Una violacion de especificacion (SPEC) NO
        rompe la viabilidad: el objetivo existe y el optimizador lo ve. Esa
        distincion es deliberada y se declara en Methods.
        """
        return np.isfinite(self.y)

    def rate(self, s: Status) -> float:
        return float(np.mean(self.status == s))


class Instance(Protocol):
    """Interfaz que toda instancia del portafolio debe cumplir."""

    name: str
    domain: str                    # HEN | STHE | LAYOUT | FLOWSHEET | SHORTCUT
    d: int
    bounds: np.ndarray             # (d, 2)
    var_names: tuple[str, ...]
    var_types: tuple[str, ...]     # "cont" | "int"
    source: str                    # cita + ruta del modelo original

    def evaluate(self, X: np.ndarray) -> EvalResult: ...


def normalize(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Lleva X al hipercubo unitario.

    Las features de paisaje sensibles a escala (dispersion, limo) exigen
    normalizar; se hace con las cotas de muestreo declaradas de la instancia,
    no con el min-max de la muestra, para que el resultado no dependa del
    presupuesto.
    """
    lo, hi = bounds[:, 0], bounds[:, 1]
    span = np.where(hi > lo, hi - lo, 1.0)
    return (X - lo) / span
