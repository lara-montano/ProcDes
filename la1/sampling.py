"""Disenos de muestreo y replicas.

Para instancias vivas (HEN, STHE, layout) se generan disenos Sobol independientes
por semilla, que es el protocolo correcto. Para instancias precomputadas el pool
es fijo y se toman subconjuntos: mide la variabilidad de las features al cambiar
que puntos entran, no al cambiar el diseno completo. La diferencia se declara en
Methods porque el subconjunto SUBESTIMA la variabilidad real.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

BUDGETS = (128, 256, 512)
N_REPS = 5

# Multiplos de la dimension usados como presupuesto. Un presupuesto fijo no sirve
# cuando el portafolio va de d=6 a d=75: n=512 es holgado en d=8 y ralo en d=75.
# La literatura ELA suele muestrear ~50*d; aqui se barren tres niveles para poder
# reportar como se mueve la estabilidad con el presupuesto.
BUDGET_MULTIPLES = (10, 20, 40)
BUDGET_FLOOR = 128


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))


def budgets_for(d: int, cap: int | None = None) -> tuple[int, ...]:
    """Presupuestos escalados a la dimension, redondeados a potencias de 2."""
    out = []
    for m in BUDGET_MULTIPLES:
        n = _next_pow2(max(BUDGET_FLOOR, m * d))
        if cap is not None:
            n = min(n, cap)
        if n not in out:
            out.append(n)
    return tuple(out)


def sobol_design(bounds: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Diseno Sobol scrambled en las cotas dadas. n debe ser potencia de 2."""
    if n & (n - 1):
        raise ValueError(f"n={n} no es potencia de 2; Sobol pierde su garantia")
    sampler = qmc.Sobol(d=bounds.shape[0], scramble=True, seed=seed)
    unit = sampler.random(n)
    return qmc.scale(unit, bounds[:, 0], bounds[:, 1])


def subsample_pool(n_pool: int, budget: int, n_reps: int = N_REPS,
                   seed: int = 20260724) -> list[np.ndarray]:
    """Subconjuntos aleatorios sin reemplazo del pool precomputado."""
    if budget > n_pool:
        raise ValueError(f"presupuesto {budget} > pool {n_pool}")
    rng = np.random.default_rng(seed)
    return [rng.choice(n_pool, size=budget, replace=False) for _ in range(n_reps)]


def sobol_blocks(n_pool: int, budget: int) -> list[np.ndarray]:
    """Bloques consecutivos alineados a potencias de 2 del pool Sobol.

    Cada bloque es a su vez una red de Sobol valida, a diferencia de un
    subconjunto aleatorio. Se usa como verificacion cruzada del resultado
    principal.
    """
    n_blocks = n_pool // budget
    return [np.arange(k * budget, (k + 1) * budget) for k in range(n_blocks)]
