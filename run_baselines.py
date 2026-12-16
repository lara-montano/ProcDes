"""Resultados de referencia: cinco optimizadores sobre el portafolio completo.

DOS PROPOSITOS
--------------
1. Una suite sin baselines es media suite. PC-Gym publica los suyos; esta suite
   debe hacer lo mismo para ser utilizable por terceros.
2. La matriz de desempeno (instancia x optimizador) es lo que habilita la
   proyeccion PILOT de MATILDA, que optimiza la separacion segun desempeno, en
   lugar del PCA no supervisado que se ha usado hasta ahora.

PROTOCOLO
---------
Presupuesto por instancia: 100*d evaluaciones, acotado a [1000, 5000]. Es el
mismo para los cinco optimizadores, que es lo unico que hace comparable la
comparacion.

Semillas: 10 por (instancia, optimizador).

**Politica ante restricciones ocultas: barrera extrema.** Un punto sin objetivo
devuelve un valor grande fijo. Es la politica `rejection` de Bussemaker et al.
(2025); se declara porque la eleccion de politica cambia el resultado, que es uno
de los temas del propio paper. Comparar politicas queda para trabajo futuro.

Uso:  ~/.venvs/la1/bin/python run_baselines.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, dual_annealing, minimize

from la1.portfolio import batch, column, flash, hen, reactor, sthe

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_SEEDS = 10
BARRIER = 1e12          # valor devuelto cuando no hay objetivo


def make_objective(inst, budget: int):
    """Envuelve la instancia con contador de presupuesto, cotas y barrera extrema.

    El recorte a las cotas NO es cosmetico. scipy no aplica cotas a Nelder-Mead
    salvo que se le pasen explicitamente, y en la prueba del 2026-07-26 eso le
    permitio encontrar en COL_EASY un diseno de 2.2e4 frente a 2.5e5 del resto:
    no por ser mejor optimizador, sino por estar buscando fuera de la caja de
    diseno (q subenfriado por encima de su cota reduce el reflujo minimo y abarata
    la columna). Recortar aqui garantiza que los cinco compitan en el mismo
    dominio, sea cual sea su manejo interno de cotas.
    """
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    state = {"n": 0, "best": np.inf, "hist": []}

    def f(x: np.ndarray) -> float:
        if state["n"] >= budget:
            return state["best"] if np.isfinite(state["best"]) else BARRIER
        state["n"] += 1
        y, _ = inst.fn(np.clip(np.asarray(x, float), lo, hi))
        val = float(y) if np.isfinite(y) else BARRIER
        if val < state["best"]:
            state["best"] = val
        return val

    return f, state


def run_random(inst, budget, seed):
    rng = np.random.default_rng(seed)
    f, st = make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    for _ in range(budget):
        f(lo + rng.random(inst.d) * (hi - lo))
    return st["best"]


def run_de(inst, budget, seed):
    """DE de scipy.

    CUIDADO CON `popsize`: en scipy la poblacion es `popsize * d`, no `popsize`.
    La primera version usaba popsize=15, que en d=75 da 1125 individuos y, con
    5000 evaluaciones de presupuesto, UNA sola generacion. DE quedaba reducido a
    muestreo aleatorio, y eso explicaba su mal resultado del 2026-07-26 (brecha
    0.589 en HEN frente a 0.633 del azar). Aqui se fija una poblacion ABSOLUTA de
    ~20-40 individuos, que deja entre 33 y 50 generaciones.
    """
    f, st = make_objective(inst, budget)
    popsize = max(2, 20 // inst.d)
    pop_abs = popsize * inst.d
    try:
        differential_evolution(f, list(map(tuple, inst.bounds)), seed=seed,
                               popsize=popsize,
                               maxiter=max(1, budget // pop_abs),
                               polish=False, init="sobol", tol=0)
    except Exception:
        pass
    return st["best"]


def run_cmaes(inst, budget, seed):
    import cma

    f, st = make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    x0 = (lo + hi) / 2.0
    sigma = float(np.median(hi - lo) / 4.0)
    try:
        es = cma.CMAEvolutionStrategy(
            x0, sigma, {"bounds": [list(lo), list(hi)], "seed": seed + 1,
                        "maxfevals": budget, "verbose": -9})
        while not es.stop() and st["n"] < budget:
            xs = es.ask()
            es.tell(xs, [f(x) for x in xs])
    except Exception:
        pass
    return st["best"]


def run_nelder(inst, budget, seed):
    """Nelder-Mead con reinicios aleatorios hasta agotar presupuesto."""
    rng = np.random.default_rng(seed)
    f, st = make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    while st["n"] < budget:
        x0 = lo + rng.random(inst.d) * (hi - lo)
        rem = budget - st["n"]
        try:
            minimize(f, x0, method="Nelder-Mead",
                     options={"maxfev": rem, "xatol": 1e-8, "fatol": 1e-8})
        except Exception:
            break
    return st["best"]


def run_pso(inst, budget, seed):
    rng = np.random.default_rng(seed)
    f, st = make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    npart = 20
    w, c1, c2 = 0.729, 1.494, 1.494
    X = lo + rng.random((npart, inst.d)) * (hi - lo)
    V = np.zeros_like(X)
    P = X.copy()
    pf = np.array([f(x) for x in X])
    g = P[int(np.argmin(pf))].copy()
    while st["n"] < budget:
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        X = np.clip(X + V, lo, hi)
        for i in range(npart):
            if st["n"] >= budget:
                break
            val = f(X[i])
            if val < pf[i]:
                pf[i], P[i] = val, X[i].copy()
        g = P[int(np.argmin(pf))].copy()
    return st["best"]


def run_sa(inst, budget, seed):
    """Recocido simulado clasico: dual_annealing SIN busqueda local.

    `no_local_search=True` es deliberado: la fase local de dual_annealing usa
    L-BFGS-B con gradientes por diferencias finitas, que sobre la barrera de
    1e12 produce gradientes basura y ademas contradice el protocolo de caja
    negra. Sin ella queda el recocido generalizado clasico, que es el metodo
    historicamente citado en diseno de procesos.
    """
    f, st = make_objective(inst, budget)
    try:
        dual_annealing(f, list(map(tuple, inst.bounds)), seed=seed,
                       maxfun=budget, maxiter=1000000, no_local_search=True)
    except Exception:
        pass
    return st["best"]


def run_ga(inst, budget, seed):
    """GA real-codificado de pymoo (SBX + mutacion polinomial), poblacion 20.

    Poblacion ABSOLUTA de 20, igual que PSO (npart=20) y por la misma razon que
    el arreglo de DE: con presupuestos de 1000-5000, poblaciones proporcionales
    a d dejan una sola generacion en d=75. La terminacion va por generaciones
    (budget/20) porque el string de terminacion por evaluaciones cambio entre
    versiones de pymoo; el envoltorio make_objective corta el presupuesto de
    todos modos.
    """
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize as pymoo_minimize

    f, st = make_objective(inst, budget)

    class _P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=inst.d, n_obj=1,
                             xl=inst.bounds[:, 0], xu=inst.bounds[:, 1])

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = f(np.asarray(x, float))

    try:
        pymoo_minimize(_P(), GA(pop_size=20),
                       ("n_gen", max(2, budget // 20)),
                       seed=seed, verbose=False)
    except Exception:
        pass
    return st["best"]


OPTIMIZERS = {"random": run_random, "DE": run_de, "CMA-ES": run_cmaes,
              "NelderMead": run_nelder, "PSO": run_pso,
              "SA": run_sa, "GA": run_ga}


def budget_for(d: int) -> int:
    return int(np.clip(100 * d, 1000, 5000))


def main() -> None:
    instances = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        instances += mod.load_all()
        keep, _ = mod.load_variants(8)
        instances += keep
    print(f"{len(instances)} instancias x {len(OPTIMIZERS)} optimizadores x {N_SEEDS} semillas")

    rows = []
    t_start = time.time()
    for k, inst in enumerate(instances, 1):
        b = budget_for(inst.d)
        t0 = time.time()
        for oname, fn in OPTIMIZERS.items():
            for seed in range(N_SEEDS):
                best = fn(inst, b, seed)
                rows.append({"instance": inst.name, "domain": inst.domain,
                             "d": inst.d, "budget": b, "optimizer": oname,
                             "seed": seed, "best": best})
        print(f"  [{k:3d}/{len(instances)}] {inst.name:22s} d={inst.d:3d} "
              f"budget={b:5d}  {time.time()-t0:6.1f}s  "
              f"(total {(time.time()-t_start)/60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "baselines.csv", index=False)

    # ---- Normalizacion: brecha relativa al mejor conocido de cada instancia
    best_known = df.groupby("instance")["best"].min()
    df["gap"] = df.apply(
        lambda r: (r["best"] - best_known[r["instance"]]) /
                  max(abs(best_known[r["instance"]]), 1e-12), axis=1)
    med = df.groupby(["domain", "optimizer"])["gap"].median().unstack()
    print("\n=== Brecha relativa mediana al mejor conocido (menor es mejor) ===")
    print(med.to_string(float_format=lambda v: f"{v:.4f}"))

    rank = (df.groupby(["instance", "optimizer"])["best"].median()
              .unstack().rank(axis=1).mean())
    print("\n=== Rango medio por optimizador (1 = mejor) ===")
    print(rank.sort_values().to_string(float_format=lambda v: f"{v:.2f}"))

    (RESULTS / "baselines_summary.json").write_text(json.dumps({
        "n_instances": len(instances), "n_seeds": N_SEEDS,
        "optimizers": list(OPTIMIZERS), "barrier": BARRIER,
        "median_gap_by_domain": med.to_dict(),
        "mean_rank": rank.to_dict()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
