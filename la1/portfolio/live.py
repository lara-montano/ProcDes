"""Instancia viva: un evaluador que se puede muestrear donde uno quiera.

A diferencia de `precomputed`, aqui el diseno de experimentos se genera al
momento, que es el protocolo correcto para el estudio de estabilidad (replicas
con disenos Sobol independientes, no submuestreos de un pool fijo).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..instance import EvalResult, Status


@dataclass
class LiveInstance:
    """Envuelve una funcion objetivo de caja negra del workspace.

    `fn` recibe un vector x y devuelve (y, status). El cronometraje lo hace esta
    clase, para que todas las instancias midan el costo de la misma manera.
    """

    name: str
    domain: str
    bounds: np.ndarray
    var_names: tuple[str, ...]
    var_types: tuple[str, ...]
    source: str
    fn: Callable[[np.ndarray], tuple[float, Status]] = field(repr=False)

    @property
    def d(self) -> int:
        return self.bounds.shape[0]

    def evaluate(self, X: np.ndarray) -> EvalResult:
        n = X.shape[0]
        y = np.empty(n)
        status = np.empty(n, dtype=int)
        seconds = np.empty(n)
        for i in range(n):
            t0 = time.perf_counter()
            try:
                val, st = self.fn(X[i])
            except Exception:
                val, st = np.nan, Status.NO_CONVERGE
            seconds[i] = time.perf_counter() - t0
            y[i] = val if np.isfinite(val) else np.nan
            status[i] = st if np.isfinite(val) else Status.NO_CONVERGE
        return EvalResult(y, status, seconds)
