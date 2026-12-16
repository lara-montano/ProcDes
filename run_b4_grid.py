"""B4 — Sensibilidad a tamano de poblacion (plan_v3 §B4, umbrales v3.1).

Objecion que cierra: "la inversion es artefacto del popsize" — PSO y GA corren
con poblacion 20 en el protocolo principal, una eleccion del implementador.

PROTOCOLO
---------
19 casos base, 30 semillas, presupuesto del protocolo principal (100d clip
[1000,5000]). Grid: PSO npart en {10,20,40,80} (mismos coeficientes de
constriccion de Clerc-Kennedy); GA pop en {10,20,40,80}; DE poblacion objetivo
en {20,40,80} — via el multiplicador de scipy max(1, round(N/d)), con la
poblacion EFECTIVA registrada por celda porque scipy la fija en multiplos de d
(piso 5) y a d alto las configs colapsan parcialmente. CMA-ES plano NO se
re-corre: sus medianas a 100d vienen de los datos v3 (mismo arnes y semillas,
deterministas). PSO npart=20 debe reproducir v3 bit a bit (regresion interna).

DESENLACES PRE-DECLARADOS (v3.1 §B4)
------------------------------------
Por cada config de PSO: head-to-head contra CMA-ES sobre los 19 casos base
(mediana de 30 semillas; en un campo de 2, el rango medio equivale a la
mayoria head-to-head).
  (i) ROBUSTEZ: CMA-ES no supera (mayoria) a NINGUNA config de PSO del grid
      -> frase de robustez en Methods.
  (ii) SENSIBILIDAD: existe config donde si -> se reporta cual y el claim se
      escopa a "under comparable default configurations".
GA y DE se reportan como documentacion de sensibilidad (brecha mediana por
config), sin criterio propio.

Uso:
  ~/.venvs/la1/bin/python run_b4_grid.py --smoke
  ~/.venvs/la1/bin/python run_b4_grid.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT = V3 / "b4_grid.csv"
N_SEEDS = 30
N_WORKERS = 8
CONFIGS = ([("PSO", n) for n in (10, 20, 40, 80)] +
           [("GA", n) for n in (10, 20, 40, 80)] +
           [("DE", n) for n in (20, 40, 80)])
COLS = ("instance", "d", "budget", "optimizer", "pop", "pop_eff", "seed", "best")

_cache: dict = {}


def _base_instances() -> dict:
    if "base" in _cache:
        return _cache["base"]
    from la1.portfolio import batch, column, flash, hen, reactor, sthe
    insts = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        insts += mod.load_all()
    _cache["base"] = {i.name: i for i in insts}
    return _cache["base"]


def run_pso_n(inst, budget, seed, npart):
    """run_pso del arnes con npart parametrico; npart=20 == protocolo."""
    import run_baselines as rb
    rng = np.random.default_rng(seed)
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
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
    return float(st["best"]), npart


def run_ga_n(inst, budget, seed, pop):
    import run_baselines as rb
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize as pymoo_minimize
    f, st = rb.make_objective(inst, budget)

    class _P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=inst.d, n_obj=1,
                             xl=inst.bounds[:, 0], xu=inst.bounds[:, 1])

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = f(np.asarray(x, float))

    try:
        pymoo_minimize(_P(), GA(pop_size=pop),
                       ("n_gen", max(2, budget // pop)),
                       seed=seed, verbose=False)
    except Exception:
        pass
    return float(st["best"]), pop


def run_de_n(inst, budget, seed, n_target):
    import run_baselines as rb
    from scipy.optimize import differential_evolution
    f, st = rb.make_objective(inst, budget)
    mult = max(1, round(n_target / inst.d))
    pop_eff = max(5, mult * inst.d)
    try:
        differential_evolution(f, list(map(tuple, inst.bounds)), seed=seed,
                               popsize=mult,
                               maxiter=max(1, budget // pop_eff),
                               polish=False, init="sobol", tol=0)
    except Exception:
        pass
    return float(st["best"]), pop_eff


RUNNERS = {"PSO": run_pso_n, "GA": run_ga_n, "DE": run_de_n}


def run_task(task):
    import run_baselines as rb
    inst = _base_instances()[task["instance"]]
    b = rb.budget_for(inst.d)
    rows = []
    for seed in task["seeds"]:
        best, pop_eff = RUNNERS[task["optimizer"]](inst, b, seed, task["pop"])
        rows.append((task["instance"], inst.d, b, task["optimizer"],
                     task["pop"], pop_eff, seed, best))
    return task, rows


def smoke():
    print("SMOKE B4: PSO npart=20 debe reproducir v3 bit a bit")
    v3 = pd.read_csv(V3 / "baselines_process_30seeds.csv")
    worst = 0.0
    for name in ("STHE_CASE1", "COL_HARD"):
        inst = _base_instances()[name]
        import run_baselines as rb
        b = rb.budget_for(inst.d)
        for seed in (0, 1):
            got, _ = run_pso_n(inst, b, seed, 20)
            ref = float(v3[(v3.instance == name) & (v3.optimizer == "PSO") &
                           (v3.seed == seed)].best.iloc[0])
            rel = abs(got - ref) / max(abs(ref), 1e-12)
            worst = max(worst, rel)
            print(f"  {name:11s} seed={seed}  rel={rel:.2e}")
    print(f"SMOKE: {'PASS' if worst < 1e-12 else 'FAIL'}")


def analyze():
    df = pd.read_csv(OUT)
    v3 = pd.read_csv(V3 / "baselines_process_30seeds.csv")
    base = sorted(df.instance.unique())
    cma = (v3[(v3.optimizer == "CMA-ES") & v3.instance.isin(base)]
           .groupby("instance").best.median())
    out = {"date": "2026-08", "criteria": "v3.1 §B4"}
    sens = []
    print(f"\n{'config':>10s} {'CMA gana':>9s} {'PSO gana':>9s}  veredicto")
    for n in (10, 20, 40, 80):
        m = (df[(df.optimizer == "PSO") & (df["pop"] == n)]
             .groupby("instance").best.median())
        cw = int((cma.loc[base] < m.loc[base]).sum())
        pw = int((m.loc[base] < cma.loc[base]).sum())
        beats = cw > pw
        sens.append(beats)
        out[f"pso_{n}"] = {"cma_wins": cw, "pso_wins": pw,
                           "cma_beats_majority": bool(beats)}
        print(f"  PSO n={n:3d} {cw:6d}/19 {pw:6d}/19  "
              f"{'CMA-ES SUPERA' if beats else 'no supera'}")
    out["branch"] = ("(ii) SENSIBILIDAD: CMA-ES supera a alguna config de PSO"
                     if any(sens) else
                     "(i) ROBUSTEZ: CMA-ES no supera a ninguna config del grid")
    # documentacion GA/DE: brecha mediana por config
    bk = pd.concat([df.groupby("instance").best.min(),
                    v3[v3.instance.isin(base)].groupby("instance").best.min()],
                   axis=1).min(axis=1)
    df["gap"] = (df.best - df.instance.map(bk)) / df.instance.map(bk).abs()
    gtab = df.groupby(["optimizer", "pop"]).gap.median().round(4)
    out["median_gap_by_config"] = {f"{o}_{p}": float(v)
                                   for (o, p), v in gtab.items()}
    print(f"\ngap mediano por config:\n{gtab.to_string()}")
    print(f"\nRAMA B4: {out['branch']}")
    (V3 / "b4_analysis.json").write_text(json.dumps(out, indent=2))
    print("results/v3/b4_analysis.json escrito")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    if args.analyze:
        analyze()
        return

    V3.mkdir(parents=True, exist_ok=True)
    names = sorted(_base_instances())
    assert len(names) == 19
    seeds = list(range(N_SEEDS))
    tasks = [{"instance": n, "optimizer": o, "pop": p, "seeds": seeds}
             for n in names for o, p in CONFIGS]
    done = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        c = pd.read_csv(OUT).groupby(["instance", "optimizer", "pop"]).seed.nunique()
        done = set(c[c >= N_SEEDS].index)
    tasks = [t for t in tasks
             if (t["instance"], t["optimizer"], t["pop"]) not in done]
    tasks.sort(key=lambda t: -_base_instances()[t["instance"]].d)
    print(f"tareas B4 pendientes: {len(tasks)} (saltadas {len(done)})", flush=True)

    new = not (OUT.exists() and OUT.stat().st_size > 0)
    fh = open(OUT, "a", newline="")
    wcsv = csv.writer(fh)
    if new:
        wcsv.writerow(COLS)
    t0, nd = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for fut in as_completed(futs):
            _, rows = fut.result()
            wcsv.writerows(rows)
            fh.flush()
            nd += 1
            if nd % 20 == 0 or nd == len(tasks):
                el = time.time() - t0
                print(f"  {nd}/{len(tasks)}  {el/60:.1f} min  "
                      f"ETA {el/nd*(len(tasks)-nd)/60:.0f} min", flush=True)
    fh.close()
    print("COMPLETO", flush=True)
    analyze()


if __name__ == "__main__":
    main()
