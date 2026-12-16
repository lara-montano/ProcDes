"""B1 — CMA-ES con reinicios (IPOP/BIPOP) + barrido de presupuesto.

Plan_v3 §B1 (firmado; umbrales v3.1). Es el contraste CONFIRMATORIO (ii) de
§0.1.2 y el experimento que decide la rama del titular. La objecion que
cierra: el "CMA-ES pierde en proceso" del paper esta medido a 100d sin
reinicios, mientras que la literatura BBOB que se cita usa IPOP/BIPOP con
presupuestos mayores — y los reinicios con poblacion creciente son el remedio
conocido para las funciones rugosas f16/f23.

PROTOCOLO
---------
- Instancias: los 19 casos base + los 3 controles HENYG (sin variantes: aqui
  los clusters son las unidades y las variantes no aportan).
- Campo: PSO (comparador), CMA-ES plano, IPOP-CMA-ES (restarts=9,
  incpopsize=2), BIPOP-CMA-ES. Mismos arnes, barrera y semillas 0..29.
- Presupuestos: niveles {1x, 4x, 16x} de budget_for(d) = clip(100d, [1000,
  5000]), con tope absoluto 120 000 evaluaciones. El nivel 1x es identico al
  protocolo principal (comparable con A4).
- Elegir DESPUES la mejor variante de CMA-ES es deliberado y conservador: se
  le da a CMA-ES su mejor cara antes de contrastarlo.

RAMAS PRE-DECLARADAS (plan_v3 §B1, escritas antes de correr)
------------------------------------------------------------
"Mejor variante" por nivel = la de menor brecha relativa mediana sobre los 19
casos base a ese nivel. Contraste primario por nivel: victorias head-to-head
de PSO sobre la mejor variante en los 19 casos base (mediana de 30 semillas;
empates excluidos), test exacto de signos UNILATERAL, Bonferroni x3 niveles.

  (i)  PERSISTE: PSO gana la fraccion head-to-head Y p<0.05 corregida en LOS
       TRES niveles -> el claim se endurece, alcance "100d-1600d".
  (ii) DESAPARECE CON PRESUPUESTO: (i) se cumple a 1x pero falla a 4x o 16x
       -> el claim se escopa a presupuestos de ingenieria (~100d).
  (iii) LOS REINICIOS CIERRAN HEN A PRESUPUESTO BASE: la brecha relativa
       mediana de la mejor variante sobre los 3 casos base HEN a 1x queda a
       menos de 0.05 de la de PSO -> el mecanismo del titular se reatribuye a
       la politica de reinicios; PUNTO DE DECISION DEL AUTOR.

Las tres ramas son publicables; la que salga se reporta (el analisis corre en
`run_b1_analysis.py` al completar las corridas).

Uso:
  ~/.venvs/la1/bin/python run_b1_sweep.py --smoke
  ~/.venvs/la1/bin/python run_b1_sweep.py
"""
from __future__ import annotations

# Fijar hilos BLAS ANTES de numpy (leccion del incidente §32.3).
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT = V3 / "b1_sweep.csv"
N_SEEDS = 30
N_WORKERS = 8
LEVELS = (1, 4, 16)
BUDGET_CAP = 120_000
COLS = ("instance", "d", "level", "budget", "optimizer", "seed", "best")

_cache: dict[str, dict] = {}


def _instances() -> dict:
    if "all" in _cache:
        return _cache["all"]
    from la1.portfolio import batch, column, flash, hen, reactor, sthe
    insts = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        insts += mod.load_all()
    insts += hen.load_all_yg()
    _cache["all"] = {i.name: i for i in insts}
    return _cache["all"]


def budget_at(d: int, level: int) -> int:
    import run_baselines as rb
    return min(rb.budget_for(d) * level, BUDGET_CAP)


def run_restart_cma(inst, budget: int, seed: int, bipop: bool) -> float:
    """IPOP (bipop=False) o BIPOP (bipop=True) via cma.fmin con reinicios.

    x0 se re-muestrea uniforme en la caja en cada reinicio con un rng propio
    sembrado por semilla (determinista). El envoltorio make_objective corta el
    presupuesto pase lo que pase; maxfevals ademas se lo dice a cma.
    """
    import cma
    import run_baselines as rb
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    rng = np.random.default_rng(seed + 777_000)
    sigma = float(np.median(hi - lo) / 4.0)

    def x0():
        return lo + rng.random(inst.d) * (hi - lo)

    try:
        cma.fmin(f, x0, sigma,
                 options={"bounds": [list(lo), list(hi)], "seed": seed + 1,
                          "maxfevals": budget, "verbose": -9},
                 restarts=9, incpopsize=2, bipop=bipop)
    except Exception:
        pass
    return float(st["best"])


def run_task(task: dict) -> tuple[dict, list[tuple]]:
    import run_baselines as rb
    inst = _instances()[task["instance"]]
    b = budget_at(inst.d, task["level"])
    runners = {"PSO": rb.run_pso, "CMA-ES": rb.run_cmaes,
               "IPOP": lambda i, bu, s: run_restart_cma(i, bu, s, False),
               "BIPOP": lambda i, bu, s: run_restart_cma(i, bu, s, True)}
    fn = runners[task["optimizer"]]
    rows = []
    for seed in task["seeds"]:
        best = fn(inst, b, seed)
        rows.append((task["instance"], inst.d, task["level"], b,
                     task["optimizer"], seed, float(best)))
    return task, rows


def smoke() -> None:
    inst = _instances()
    print("SMOKE B1: presupuesto respetado + sanidad de reinicios")
    import run_baselines as rb
    for name in ("COL_EASY", "HEN_2H2C"):
        i = inst[name]
        for level in (1, 4):
            b = budget_at(i.d, level)
            f, st = rb.make_objective(i, b)
            del f
            t0 = time.time()
            best = run_restart_cma(i, b, 0, False)
            print(f"  {name:10s} L{level} budget={b:6d}  IPOP best={best:.5g}"
                  f"  {time.time()-t0:5.1f}s")
    # determinismo
    a = run_restart_cma(inst["COL_EASY"], 1000, 3, False)
    b_ = run_restart_cma(inst["COL_EASY"], 1000, 3, False)
    print(f"  determinismo IPOP (misma semilla): {'PASS' if a == b_ else 'FAIL'}"
          f" ({a:.6g} vs {b_:.6g})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    V3.mkdir(parents=True, exist_ok=True)
    names = list(_instances())
    assert len(names) == 22, names
    seeds = list(range(N_SEEDS))
    tasks = [{"instance": n, "level": lv, "optimizer": o, "seeds": seeds}
             for n in names for lv in LEVELS
             for o in ("PSO", "CMA-ES", "IPOP", "BIPOP")]

    done: set = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        df = pd.read_csv(OUT)
        c = df.groupby(["instance", "level", "optimizer"]).seed.nunique()
        done = set(c[c >= N_SEEDS].index)
    tasks = [t for t in tasks
             if (t["instance"], t["level"], t["optimizer"]) not in done]
    tasks.sort(key=lambda t: -(_instances()[t["instance"]].d * t["level"]))
    print(f"tareas B1 pendientes: {len(tasks)} (saltadas {len(done)})",
          flush=True)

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
                print(f"  {nd}/{len(tasks)} tareas  {el/60:.1f} min  "
                      f"ETA {el/nd*(len(tasks)-nd)/3600:.1f} h", flush=True)
    fh.close()
    print("COMPLETO", flush=True)


if __name__ == "__main__":
    main()
