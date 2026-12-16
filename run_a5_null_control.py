"""A5 v2 — Control negativo del pipeline estadistico (plan_v3 §A5).

HISTORIA
--------
v1 (2026-07-30, results/v3/a5_null_control.json): los dos procedimientos
originales DESCALIBRARON — bootstrap percentil de clusters FPR 5.9-8.6 %,
permutacion cruda de (w,n) FPR 3.6-11.9 % para alpha=5 %. El control hizo su
trabajo: es el quinto bug de arnes del proyecto, esta vez en la estadistica.

Diagnostico: (a) el bootstrap percentil con 19 clusters es levemente
anticonservador, comportamiento conocido; (b) la permutacion cruda viola
intercambiabilidad porque los tamanos de cluster difieren sistematicamente
entre suites (proceso ~8 instancias/cluster, BBOB 45): permutar pares (w,n)
mezcla varianzas distintas y el error depende de sigma, que es exactamente el
patron observado (FPR 0.12 con sigma=0.5, 0.04-0.06 con sigma=1.5).

Remedio (v2): analizar PROPORCIONES POR CLUSTER como unidades con estadistico
studentizado, que absorbe la heterogeneidad de varianza (cluster-summary
analysis; permutacion studentizada en la linea de Janssen 1997 y
Chung & Romano 2013).

v2 (results/v3/a5_null_control_v2.json): Welch y permutacion studentizada
sobre proporciones por cluster calibraron en 8 de 9 celdas y AMBAS fallaron en
(p0=0.05, sigma=0.5): FPR 0.074/0.077. Diagnostico: victorias raras + clusters
de ~8 -> proporciones dominadas por ceros, la aproximacion t sufre la
asimetria. Remedio v3: transformacion arcoseno-raiz (estabilizador de varianza
binomial: var ~ 1/(4n) independiente de p, con correccion de Anscombe), que
ataca la causa y no el sintoma.

v3 (results/v3/a5_null_control_v3.json): la transformacion arcoseno EMPEORO
la calibracion (FPR 0.11-0.25 en p0=0.05). Mecanismo identificado: la
correccion de Anscombe introduce un sesgo dependiente de n — con w=0, la
proporcion corregida es 0.375/(n+0.75), distinta para n~8 que para n=45 — asi
que bajo H0 las MEDIAS transformadas difieren entre suites por construccion, y
el test detecta el sesgo del propio transform. Leccion general: cualquier
transform no lineal introduce sesgo de Jensen dependiente de n; con tamanos de
cluster desiguales entre suites, la media de proporciones CRUDAS es el unico
estimando insesgado de E[p_c]. Los transforms quedan descartados
estructuralmente, no empiricamente.

Ademas, v3 re-estimo los procedimientos crudos con semilla nueva y 2000
replicas: calibrados en las 9 celdas. La celda que fallo en v2 (0.074 con 1000
replicas) da 0.057 en v3; agrupando v2+v3, 188/3000 = 0.063 +/- 0.009 —
dentro de banda. El fallo de v2 fue ruido de Monte Carlo en la frontera de la
compuerta.

COMPUERTA PRE-DECLARADA v4 (escrita antes de correr, 2026-07-30)
----------------------------------------------------------------
Precision decisiva: 10_000 replicas por celda (error MC ~ +/-0.2 pp), mismas
9 celdas de v2/v3 (sin mover la reja), banda [0.03, 0.07], SOLO los dos
procedimientos crudos sobre proporciones por cluster:

  1. Si el WELCH t calibra en todas las celdas -> PRIMARIO de A1 (es el mas
     simple de reportar y el que un revisor puede reproducir a mano).
  2. Si no, y la PERMUTACION STUDENTIZADA calibra en todas -> ella es el
     primario.
  3. Si ninguna calibra a esta precision -> v5 con test de Monte Carlo
     parametrico beta-binomial; no se tocan datos reales.

v4b (2026-11-13, results/v3/a5_null_control_v4b.json; escrito antes de correr):
la correccion de la suite retiro cuatro variantes inalcanzables y los tamanos
de cluster de proceso cambiaron (STHE_CASE3 queda con 4 instancias y COL_HARD
con 7; antes los 19 tenian de 7 a 9). Se repite la compuerta v4 SIN cambios
(10 000 replicas, las mismas 9 celdas, banda [0.03, 0.07], los dos
procedimientos crudos, misma regla de decision) con los tamanos vigentes y
semilla nueva. El artefacto v4 se conserva sin tocar. Si Welch deja de calibrar
con estos tamanos, la regla 2 de arriba aplica tal cual: la permutacion
studentizada pasa a ser el contraste primario y el manuscrito lo declara.

Uso:  ~/.venvs/la1/bin/python run_a5_null_control.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from la1.stats import (arcsine_props, cluster_bootstrap_diff,
                       cluster_permutation_diff, simulate_null_suite,
                       studentized_permutation, welch_t_clusters)

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"

ALPHA = 0.05
N_REPS = 10_000
N_BOOT = 10_000
N_PERM = 2_000
P0_GRID = (0.05, 0.15, 0.35)
SIGMA_GRID = (0.5, 1.0, 1.5)
GATE_LO, GATE_HI = 0.03, 0.07
MASTER_SEED = 20260734        # v4b; semillas v1-v4 = ...30/31/32/33


def process_cluster_sizes() -> np.ndarray:
    df = pd.read_csv(HERE / "results" / "baselines.csv")
    names = df["instance"].unique()
    base = pd.Series([n.split("_v")[0] for n in names])
    sizes = base.value_counts().sort_index()
    assert len(names) == 164 and len(sizes) == 19
    return sizes.to_numpy()


def main() -> None:
    sizes_proc = process_cluster_sizes()
    sizes_bbob = np.full(24, 45)
    print(f"clusters: proceso 19 (tam {sizes_proc.min()}-{sizes_proc.max()}), "
          f"BBOB 24x45")

    rng = np.random.default_rng(MASTER_SEED)
    cells = []
    t0 = time.time()
    for p0 in P0_GRID:
        for sigma in SIGMA_GRID:
            fp = {"welch": 0, "stud_perm": 0}
            for _ in range(N_REPS):
                wp = simulate_null_suite(sizes_proc, p0, sigma, rng)
                wb = simulate_null_suite(sizes_bbob, p0, sigma, rng)
                pp, pb = wp / sizes_proc, wb / sizes_bbob
                fp["welch"] += welch_t_clusters(pp, pb)["p"] < ALPHA
                fp["stud_perm"] += studentized_permutation(
                    pp, pb, n_perm=N_PERM, rng=rng)["p"] < ALPHA
            cell = {"p0": p0, "sigma": sigma,
                    **{f"fpr_{k}": v / N_REPS for k, v in fp.items()}}
            cells.append(cell)
            print(f"  p0={p0:.2f} s={sigma:.1f}  "
                  f"welch={cell['fpr_welch']:.4f}  "
                  f"stud={cell['fpr_stud_perm']:.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    ok = {m: all(GATE_LO <= c[f"fpr_{m}"] <= GATE_HI for c in cells)
          for m in ("welch", "stud_perm")}
    if ok["welch"]:
        verdict = "PASS: Welch t sobre proporciones por cluster -> PRIMARIO de A1"
    elif ok["stud_perm"]:
        verdict = ("PASS (fallback): permutacion studentizada -> PRIMARIO "
                   "de A1")
    else:
        verdict = "FAIL v4: STOP, v5 con bootstrap parametrico beta-binomial"

    out = {"date": "2026-11-13", "version": "4b", "alpha": ALPHA,
           "cluster_sizes_process": [int(v) for v in sizes_proc],
           "n_reps": N_REPS, "gate": [GATE_LO, GATE_HI],
           "master_seed": MASTER_SEED, "cells": cells, "calibrated": ok,
           "verdict": verdict}
    V3.mkdir(parents=True, exist_ok=True)
    (V3 / "a5_null_control_v4b.json").write_text(json.dumps(out, indent=2),
                                                 encoding="utf-8")
    print(f"\nVEREDICTO A5 v4b: {verdict}")


if __name__ == "__main__":
    main()
