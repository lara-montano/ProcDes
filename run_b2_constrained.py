"""B2 — bbob-constrained: el confound "penalizado vs irrestricto" (plan_v3 §B2).

Limitation 4 autodeclarada del manuscrito: BBOB es irrestricta y siempre
evaluable, mientras que nuestras instancias viven casi enteramente en region
penalizada. Parte de lo que medimos como "real vs sintetico" podria ser
"penalizado vs no penalizado". B2 corre el mismo protocolo sobre una suite
sintetica QUE SI TIENE RESTRICCIONES y compara.

ALCANCE (declarado): B2 prueba UNICAMENTE el confound de penalizacion. Las
restricciones ocultas (status 1: el solver no devuelve objetivo) no tienen
analogo sintetico y quedan fuera.

PROTOCOLO
---------
- Suite `bbob-constrained` de COCO (coco-experiment 2.8.2): 54 funciones,
  instancias-transformacion 1-5, en las dimensiones que la suite ofrece y que
  solapan con nuestro rango: **5, 10, 20** (la suite ofrece 2,3,5,10,20,40;
  nuestro portafolio va de 4 a 75). 54 x 5 x 3 = 810 instancias.
- Penalizacion GRADUADA, espejo exacto del status 3 del portafolio de proceso
  (NO barrera extrema; la barrera solo aplica a restricciones ocultas):
      y = f + 10 * f_scale * (violacion / c_scale)
  con `f_scale` = mediana de f y `c_scale` = mediana de la violacion positiva,
  ambas sobre una muestra Sobol de referencia de 256 puntos por instancia.
  Asi el peso de la penalizacion en la violacion tipica es 10x el objetivo
  tipico, que es la convencion `PENALTY_FACTOR = 10` de las familias de
  proceso.
- 7 optimizadores, 30 semillas, presupuesto 100d acotado a [1000, 5000]:
  identico al protocolo principal.

DESENLACES PRE-DECLARADOS (plan_v3 §B2 v3.1; tau sin random, regla A2)
----------------------------------------------------------------------
Referencia: tau(proceso, BBOB irrestricta) = -0.067 (results/v3/stats_v3.json).
  (a) |tau_constrained - tau_BBOB| < 0.3  -> el confound se cierra a nuestro
      favor: la separacion no es solo "restringido vs irrestricto"; la
      Limitation 4 se sustituye por este resultado.
  (b) tau_constrained - tau_BBOB >= 0.3   -> buena parte del no-transfer es
      efecto de las restricciones; la recomendacion del paper CAMBIA: la
      evidencia sintetica pertinente es la restringida, no BBOB plana.

Uso:
  ~/.venvs/la1/bin/python run_b2_constrained.py --smoke
  ~/.venvs/la1/bin/python run_b2_constrained.py
  ~/.venvs/la1/bin/python run_b2_constrained.py --analyze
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
OUT = V3 / "b2_constrained.csv"
DIMS = (5, 10, 20)
IIDS = (1, 2, 3, 4, 5)
N_SEEDS = 30
N_WORKERS = 8
REF_N = 256
PENALTY_FACTOR = 10.0
COLS = ("instance", "fid", "iid", "d", "budget", "optimizer", "seed", "best")


def make_penalized(fid: int, iid: int, d: int):
    """Devuelve (fn, bounds) con el objetivo penalizado y sus escalas."""
    import cocoex
    from la1.sampling import sobol_design
    suite = cocoex.Suite("bbob-constrained", "",
                         f"function_indices:{fid} instance_indices:{iid} "
                         f"dimensions:{d}")
    p = suite.get_problem(0)
    lo = np.asarray(p.lower_bounds, float)
    hi = np.asarray(p.upper_bounds, float)
    bounds = np.column_stack([lo, hi])

    def violation(x):
        c = np.asarray(p.constraint(x), float)
        return float(np.maximum(c, 0.0).sum())

    ref = sobol_design(bounds, REF_N, seed=99)
    fs = np.array([p(x) for x in ref], float)
    vs = np.array([violation(x) for x in ref], float)
    f_scale = float(np.median(np.abs(fs))) or 1.0
    pos = vs[vs > 0]
    c_scale = float(np.median(pos)) if pos.size else 1.0

    def fn(x):
        return float(p(x)) + PENALTY_FACTOR * f_scale * (violation(x) / c_scale)

    return fn, bounds, {"f_scale": f_scale, "c_scale": c_scale,
                        "feasible_frac": float((vs <= 0).mean())}


class _Inst:
    """Adaptador minimo al contrato que espera run_baselines."""
    def __init__(self, name, fn, bounds):
        self.name, self.bounds = name, bounds
        self.d = bounds.shape[0]
        self.domain = "BBOB-CONS"
        self.fn = lambda x: (fn(x), 0)


def run_task(task):
    import run_baselines as rb
    fn, bounds, meta = make_penalized(task["fid"], task["iid"], task["d"])
    inst = _Inst(task["name"], fn, bounds)
    b = rb.budget_for(inst.d)
    runner = rb.OPTIMIZERS[task["optimizer"]]
    rows = []
    for seed in task["seeds"]:
        rows.append((task["name"], task["fid"], task["iid"], task["d"], b,
                     task["optimizer"], seed, float(runner(inst, b, seed))))
    return task, rows, meta


def smoke():
    import run_baselines as rb
    print("SMOKE B2: penalizacion, escalas y presupuesto")
    for fid, d in ((1, 5), (17, 10)):
        fn, bounds, meta = make_penalized(fid, 1, d)
        inst = _Inst(f"f{fid}_d{d}", fn, bounds)
        b = rb.budget_for(d)
        t0 = time.time()
        best = rb.OPTIMIZERS["PSO"](inst, b, 0)
        a = rb.OPTIMIZERS["PSO"](inst, b, 0)
        print(f"  f{fid:02d} d={d}  factibles(ref)={meta['feasible_frac']:.1%}  "
              f"f_scale={meta['f_scale']:.3g} c_scale={meta['c_scale']:.3g}  "
              f"PSO={best:.6g}  determinista={'PASS' if best == a else 'FAIL'}  "
              f"{time.time()-t0:.1f}s")


def analyze():
    from scipy import stats as sps
    OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
    S = json.loads((V3 / "stats_v3.json").read_text())
    df = pd.read_csv(OUT)
    med = df.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]

    def frac_wins(m):                      # misma regla de empates que A1
        mn = m.min(axis=1)
        tol = 1e-9 * np.maximum(1.0, mn.abs())
        W = m.sub(mn, axis=0).le(tol, axis=0).astype(float)
        return W.div(W.sum(axis=1), axis=0)

    Wc = frac_wins(med)
    share_c = np.array([Wc[o].mean() for o in OPTS])
    share_p = np.array([S["a1"][o]["proc_frac"] for o in OPTS])
    mask = np.array([o != "random" for o in OPTS])
    tau_c = float(sps.kendalltau(share_p[mask], share_c[mask]).statistic)
    tau_b = S["a2_tau"]["tau_no_random"]
    delta = tau_c - tau_b
    branch = ("(a) el confound se cierra: la separacion no es un efecto de "
              "restricciones" if abs(delta) < 0.3 else
              "(b) buena parte del no-transfer es efecto de restricciones")
    out = {"date": "2026-08-01", "n_instances": int(len(med)),
           "dims": list(DIMS), "iids": list(IIDS), "n_seeds": N_SEEDS,
           "share_constrained": dict(zip(OPTS, share_c.round(4))),
           "share_process": dict(zip(OPTS, share_p.round(4))),
           "tau_process_vs_constrained": tau_c,
           "tau_process_vs_bbob": tau_b, "delta": delta,
           "threshold": 0.3, "branch": branch}
    (V3 / "b2_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"{'opt':11s} {'proceso':>8s} {'bbob-cons':>10s} {'bbob':>8s}")
    for i, o in enumerate(OPTS):
        print(f"{o:11s} {share_p[i]:8.1%} {share_c[i]:10.1%} "
              f"{S['a1'][o]['bbob_frac']:8.1%}")
    print(f"\ntau(proceso, bbob-constrained) = {tau_c:+.3f}")
    print(f"tau(proceso, bbob irrestricta) = {tau_b:+.3f}")
    print(f"delta = {delta:+.3f}  (umbral 0.3)\n\nRAMA B2: {branch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    if args.analyze:
        return analyze()

    V3.mkdir(parents=True, exist_ok=True)
    seeds = list(range(N_SEEDS))
    import run_baselines as rb
    tasks = [{"fid": f, "iid": i, "d": d, "optimizer": o, "seeds": seeds,
              "name": f"CONS_f{f:02d}_i{i}_d{d}"}
             for f in range(1, 55) for i in IIDS for d in DIMS
             for o in rb.OPTIMIZERS]
    done = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        c = pd.read_csv(OUT).groupby(["instance", "optimizer"]).seed.nunique()
        done = set(c[c >= N_SEEDS].index)
    tasks = [t for t in tasks if (t["name"], t["optimizer"]) not in done]
    tasks.sort(key=lambda t: -t["d"])
    print(f"tareas B2 pendientes: {len(tasks)} (saltadas {len(done)})", flush=True)

    new = not (OUT.exists() and OUT.stat().st_size > 0)
    fh = open(OUT, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(COLS)
    t0, nd = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for fut in as_completed(futs):
            _, rows, _ = fut.result()
            w.writerows(rows)
            fh.flush()
            nd += 1
            if nd % 100 == 0 or nd == len(tasks):
                el = time.time() - t0
                print(f"  {nd}/{len(tasks)}  {el/60:.1f} min  "
                      f"ETA {el/nd*(len(tasks)-nd)/3600:.1f} h", flush=True)
    fh.close()
    print("COMPLETO", flush=True)
    analyze()


if __name__ == "__main__":
    main()
