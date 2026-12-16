"""Verifica que el rescate de metamodelos simples reproduce a pflacco exactamente.

El rescate (`la1.features.ela_meta_identifiable_subset`) no redefine nada: usa la
misma regresion de sklearn y las mismas formulas que `pflacco.calculate_ela_meta`,
y solo omite los dos modelos con interacciones. Este script lo demuestra sobre
instancias donde pflacco corre sin problema, comparando las siete features
compartidas.

Uso:  ~/.venvs/la1/bin/python validate_ela_meta.py
"""
from __future__ import annotations

import numpy as np
from pflacco.classical_ela_features import calculate_ela_meta

from la1.features import ela_meta_identifiable_subset
from la1.instance import normalize
from la1.portfolio.hen import load_hen
from la1.portfolio.sthe import load_sthe
from la1.sampling import sobol_design

SHARED = [
    "ela_meta.lin_simple.adj_r2",
    "ela_meta.lin_simple.intercept",
    "ela_meta.lin_simple.coef.min",
    "ela_meta.lin_simple.coef.max",
    "ela_meta.lin_simple.coef.max_by_min",
    "ela_meta.quad_simple.adj_r2",
    "ela_meta.quad_simple.cond",
]


def compare(inst, n: int, seed: int = 11) -> float:
    X = sobol_design(inst.bounds, n, seed=seed)
    res = inst.evaluate(X)
    v = res.viable
    X01, y = normalize(X[v], inst.bounds), res.y[v]

    ref = calculate_ela_meta(X01, y)
    mine = ela_meta_identifiable_subset(X01, y)

    print(f"\n{inst.name}  d={inst.d}  n={n}  (viables {v.sum()})")
    worst = 0.0
    for k in SHARED:
        a, b = ref.get(k, np.nan), mine.get(k, np.nan)
        if not (np.isfinite(a) and np.isfinite(b)):
            print(f"  {k:42s}  pflacco={a!r}  propio={b!r}  -> NO COMPARABLE")
            continue
        rel = abs(a - b) / max(abs(a), 1e-12)
        worst = max(worst, rel)
        flag = "OK" if rel < 1e-9 else "DIFIERE"
        print(f"  {k:42s}  {a: .10g}  vs {b: .10g}   err.rel={rel:.2e}  {flag}")
    return worst


def main() -> None:
    worst = 0.0
    for inst, n in ((load_hen("2H2C"), 512),
                    (load_sthe("CASE1"), 512),
                    (load_sthe("CASE3"), 1024),
                    (load_hen("3H3C"), 1024)):
        worst = max(worst, compare(inst, n))
    print(f"\nPeor error relativo sobre todas las comparaciones: {worst:.3e}")
    print("Equivalencia numerica" if worst < 1e-9 else "REVISAR: hay divergencia")


if __name__ == "__main__":
    main()
