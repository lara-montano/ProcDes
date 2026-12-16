"""Utilidades compartidas para variantes parametricas de instancias.

Una variante perturba las CONDICIONES DE OPERACION del caso, no las variables de
diseno: es un problema distinto para el disenador (cambia el duty exigido, la
holgura, el objetivo), pero resuelto por el mismo evaluador.

Dos reglas aprendidas el 2026-07-25 y que aplican a todas las familias:

1. **Semilla determinista.** Nada de `hash()` sobre cadenas: esta aleatorizado
   por proceso (PYTHONHASHSEED) y hace que la misma variante sea un caso distinto
   en cada corrida.
2. **Filtro de degeneracion.** Una perturbacion puede dejar el caso fisicamente
   imposible; entonces todo diseno falla igual, y queda constante, y las features
   ELA colapsan a valores que solo dependen de X. Como X es el mismo diseno Sobol
   para toda la familia, variantes distintas producen features IDENTICAS y la
   dispersion medida se infla. Hay que rechazarlas antes de medir nada.
"""
from __future__ import annotations

import numpy as np

DEGENERACY_CV = 1e-6
FAMILY_OFFSET = {"STHE": 0, "COLUMN": 100_000, "REACTOR": 200_000,
                 "FLASH": 300_000, "BATCH": 400_000, "HEN": 500_000}


def seed_for(family: str, case_index: int, variant: int) -> int:
    """Semilla reproducible entre procesos y sin colisiones entre familias."""
    return FAMILY_OFFSET.get(family, 900_000) + 1000 * (case_index + 1) + variant


def perturb(base: dict, ranges: dict, rng: np.random.Generator,
            additive_keys: tuple[str, ...] = ()) -> dict:
    """Copia el caso y perturba las claves indicadas.

    Las claves listadas en `additive_keys` se perturban sumando; el resto,
    multiplicando. Las claves ausentes del caso base se ignoran.
    """
    case = dict(base)
    for key, (lo, hi) in ranges.items():
        if key not in base:
            continue
        delta = float(rng.uniform(lo, hi))
        case[key] = base[key] + delta if key in additive_keys else base[key] * delta
    return case


def is_degenerate(inst, n: int = 256, seed: int = 5) -> bool:
    """True si el objetivo es (casi) constante o casi no hay puntos evaluables."""
    from .sampling import sobol_design

    y = inst.evaluate(sobol_design(inst.bounds, n, seed=seed)).y
    y = y[np.isfinite(y)]
    if len(y) < 20:
        return True
    return float(np.std(y) / max(abs(np.mean(y)), 1e-12)) < DEGENERACY_CV


def filter_degenerate(instances: list) -> tuple[list, list[str]]:
    """Separa instancias utilizables de las degeneradas (una sola evaluacion)."""
    keep, dropped = [], []
    for inst in instances:
        if is_degenerate(inst):
            dropped.append(inst.name)
        else:
            keep.append(inst)
    return keep, dropped
