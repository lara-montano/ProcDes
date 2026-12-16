"""TAREA C — Conteo de reinicios reales de IPOP/BIPOP en el barrido B1.

PROPOSITO
---------
Objecion del arbitro: el claim "la ventaja de PSO en las redes de intercambio
de calor sobrevive a los reinicios" presupone que hubo reinicios. En B1, IPOP y
BIPOP dan resultados identicos en todas las corridas de HEN_3H3C y HEN_5H5C,
lo que sugiere que el primer CMA-ES agota el presupuesto antes de reiniciar.
Este script re-ejecuta IPOP y BIPOP EXACTAMENTE como
`run_b1_sweep.run_restart_cma` y solo anade instrumentacion de lectura
(callbacks de cma.fmin) para contar cuantas corridas de CMA-ES arrancaron,
con que poblacion, cuantas evaluaciones uso cada una y si BIPOP entro alguna
vez al regimen de poblacion pequena.

CRITERIOS PRE-DECLARADOS (copiados del encargo, sin cambios)
------------------------------------------------------------
Pre-declared design: re-run IPOP-CMA-ES and BIPOP-CMA-ES exactly as
run_b1_sweep.run_restart_cma (same seeds 0-29, budgets via budget_at, x0
sampler, sigma, options) but with a cma.fmin callback that records, per run,
the number of CMA-ES runs started (restarts = runs - 1), the population size of
each run, evaluations used, and whether any run used the small-population BIPOP
regime. The callback must not change behavior: prove that best values
reproduce results/v3/b1_sweep.csv bit for bit for every run you execute (all of
them, not a sample). Scope: mandatory for the 3 HEN base cases (HEN_2H2C,
HEN_3H3C, HEN_5H5C) at levels 1, 4 and 16; then, time permitting (estimate
first), the other 16 base cases at level 16 only; say what you skipped.

Pre-declared reading: for each (case, level) report the median and range of
restarts for IPOP and BIPOP. If at d=27 and d=75 the median number of restarts
at a level is 0, the manuscript cannot say the advantage survives restarts at
that level; state at which levels restarts actually occurred. Explain (from
pycma source, cma.evolution_strategy fmin) why IPOP and BIPOP coincide when
they do.

NOTAS DE IMPLEMENTACION
-----------------------
- "Corrida de CMA-ES arrancada" = cada instancia de CMAEvolutionStrategy que
  fmin construye; se detecta con `init_callback` (se llama al final de cada
  inicializacion, incluso si la corrida no llega a iterar). `callback` (al final
  de cada iteracion) solo lee contadores. Ningun callback llama es.stop(), ni
  consume np.random, ni modifica `es`; ademas van envueltos en try/except para
  que un error de instrumentacion no pueda abortar fmin (lo que cambiaria el
  resultado).
- Evaluaciones reales por corrida = incremento del contador del envoltorio
  make_objective entre arranques (incluye la evaluacion de la media final,
  eval_final_mean=True por defecto en pycma). Evaluaciones de cma
  (es.countevals) tambien se guardan: pasado el presupuesto el envoltorio
  devuelve el mejor valor sin contar, y cma solo para por 'maxfevals' cuando
  countevals - 1 >= maxfevals.
- Regimen por corrida: 'first' (irun 0), 'large' (sigma0 sin reducir, poblacion
  duplicada) o 'small' (solo BIPOP: sigma0 multiplicado por 0.01**U < 1).
- Reproduccion bit a bit: float.hex(best) == float.hex(best almacenado) para
  CADA corrida ejecutada; cualquier discrepancia se reporta y detiene la lectura.
- Lecturas ADICIONALES (rotuladas como tales en el JSON, no pre-declaradas):
  fraccion del presupuesto real consumida por las corridas de reinicio, si el
  mejor valor mejoro despues de la primera corrida, y verificacion empirica de
  la explicacion de pycma (IPOP == BIPOP en toda corrida sin regimen pequeno).

Uso:
  OPENBLAS_NUM_THREADS=1 ... PYTHONHASHSEED=12345 \
  ~/.venvs/la1/bin/python run_b1_restart_counts.py --smoke
  ~/.venvs/la1/bin/python run_b1_restart_counts.py --scope hen
  ~/.venvs/la1/bin/python run_b1_restart_counts.py --scope others
  ~/.venvs/la1/bin/python run_b1_restart_counts.py --summarize
Salida: results/v3/b1_restart_counts.csv (una fila por corrida) y
        results/v3/b1_restart_counts.json (resumen + lectura).
"""
from __future__ import annotations

# Fijar hilos BLAS ANTES de numpy (mismo bloque que run_v3_baselines.py).
# PYTHONHASHSEED solo surte efecto en los workers (spawn); el proceso padre
# debe lanzarse con la variable exportada.
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONHASHSEED"] = "12345"

import argparse
import csv
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
STORED = V3 / "b1_sweep.csv"
OUT_CSV = V3 / "b1_restart_counts.csv"
OUT_JSON = V3 / "b1_restart_counts.json"
N_SEEDS = 30
N_WORKERS = 3
HEN_CASES = ("HEN_2H2C", "HEN_3H3C", "HEN_5H5C")
HEN_LEVELS = (1, 4, 16)
OTHER_LEVELS = (16,)
VARIANTS = ("IPOP", "BIPOP")
# Estimacion previa (2026-10-30, una corrida IPOP semilla 0 por caso, 1 hilo):
# 16 casos no-HEN a 16x suman 99.9 s por semilla -> 2 variantes x 30 semillas
# ~ 6000 s secuenciales ~ 33 min con 3 workers. HEN_5H5C 16x: 12.9 s/corrida.
TIMING_ESTIMATE = {
    "others_L16_seed0_IPOP_total_s": 99.9,
    "others_L16_projected_worker_s": 2 * 30 * 99.9,
    "others_L16_projected_wall_min_3_workers": round(2 * 30 * 99.9 / 3 / 60, 1),
    "HEN_5H5C_L16_seed0_s": {"IPOP": 12.9, "BIPOP": 13.1},
    "HEN_3H3C_L16_seed0_IPOP_s": 3.8,
}

COLS = ("instance", "family", "d", "level", "budget", "optimizer", "seed",
        "best", "best_stored", "best_hex", "reproduces_bitwise",
        "n_runs_started", "n_restarts", "n_runs_with_real_evals",
        "n_restarts_effective", "n_large_restarts", "n_small_runs",
        "any_small_regime", "popsizes", "regimes", "sigma_factors",
        "real_evals_per_run", "cma_countevals_end_per_run", "iters_per_run",
        "stops_per_run", "first_run_stop", "first_run_hit_maxfevals",
        "real_evals_total", "real_evals_first_run", "frac_budget_restarts",
        "best_after_first_run", "improved_after_first_run", "fmin_exception",
        "callback_errors", "seconds")


def _family(name: str) -> str:
    for pre, fam in (("STHE", "STHE"), ("HEN", "HEN"), ("COL", "COLUMN"),
                     ("CSTR", "REACTOR"), ("FLASH", "FLASH"),
                     ("BATCH", "BATCH")):
        if name.startswith(pre):
            return fam
    raise KeyError(name)


def run_restart_cma_instrumented(inst, budget: int, seed: int,
                                 bipop: bool) -> tuple[float, dict]:
    """Copia literal de run_b1_sweep.run_restart_cma + callbacks de lectura.

    Lo unico que cambia frente al original son los dos argumentos
    `callback` e `init_callback` de cma.fmin y el registro de la excepcion
    (el original la traga con `pass`; aqui se traga igual y se anota).
    """
    import cma
    import cma.evolution_strategy as cma_es
    import run_baselines as rb
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    rng = np.random.default_rng(seed + 777_000)
    sigma = float(np.median(hi - lo) / 4.0)

    def x0():
        return lo + rng.random(inst.d) * (hi - lo)

    runs: list[dict] = []
    cb_errors: list[str] = []

    def _on_init(es):  # una vez por corrida de CMA-ES construida
        try:
            runs.append({
                "popsize": int(es.sp.popsize),
                "sigma0": float(es.sigma0),
                "maxiter": float(es.opts["maxiter"]),
                "cma_seed": es.opts["seed"],
                "countevals_start": int(es.countevals),
                "real_start": int(st["n"]),
                "best_start": float(st["best"]),
                "iters": 0,
                "countevals_end": int(es.countevals),
            })
        except Exception as e:  # nunca propagar
            cb_errors.append("init:" + repr(e))

    def _on_iter(es):  # al final de cada iteracion; solo lectura
        try:
            runs[-1]["iters"] = int(es.countiter)
            runs[-1]["countevals_end"] = int(es.countevals)
        except Exception as e:
            cb_errors.append("iter:" + repr(e))

    exc = ""
    try:
        cma.fmin(f, x0, sigma,
                 options={"bounds": [list(lo), list(hi)], "seed": seed + 1,
                          "maxfevals": budget, "verbose": -9},
                 restarts=9, incpopsize=2, bipop=bipop,
                 callback=_on_iter, init_callback=_on_init)
    except Exception as e:
        exc = repr(e)
    stops = [sorted(dict(s).keys()) for s in cma_es.all_stoppings]
    real_total = int(st["n"])

    # evaluaciones reales por corrida = diferencias entre arranques
    starts = [r["real_start"] for r in runs] + [real_total]
    for k, r in enumerate(runs):
        r["real_evals"] = starts[k + 1] - starts[k]
        if k == 0:
            r["regime"] = "first"
        elif r["sigma0"] != sigma:
            r["regime"] = "small"
        else:
            r["regime"] = "large"
        r["sigma_factor"] = r["sigma0"] / sigma
        r["stop"] = stops[k] if k < len(stops) else []
    rec = {"runs": runs, "stops": stops, "real_total": real_total,
           "exception": exc, "cb_errors": cb_errors, "sigma": sigma}
    return float(st["best"]), rec


def _row(inst, level, budget, opt, seed, best, stored, rec, secs) -> dict:
    runs = rec["runs"]
    n = len(runs)
    n_eff = sum(1 for r in runs if r["real_evals"] > 0)
    regimes = [r["regime"] for r in runs]
    first = runs[0] if runs else None
    real_first = first["real_evals"] if first else 0
    best_after_first = (runs[1]["best_start"] if n > 1 else best)
    return {
        "instance": inst.name, "family": _family(inst.name), "d": inst.d,
        "level": level, "budget": budget, "optimizer": opt, "seed": seed,
        "best": repr(best), "best_stored": repr(stored),
        "best_hex": float(best).hex(),
        "reproduces_bitwise": float(best).hex() == float(stored).hex(),
        "n_runs_started": n, "n_restarts": max(n - 1, 0),
        "n_runs_with_real_evals": n_eff,
        "n_restarts_effective": max(n_eff - 1, 0),
        "n_large_restarts": regimes.count("large"),
        "n_small_runs": regimes.count("small"),
        "any_small_regime": "small" in regimes,
        "popsizes": ";".join(str(r["popsize"]) for r in runs),
        "regimes": ";".join(regimes),
        "sigma_factors": ";".join(repr(r["sigma_factor"]) for r in runs),
        "real_evals_per_run": ";".join(str(r["real_evals"]) for r in runs),
        "cma_countevals_end_per_run": ";".join(
            str(r["countevals_end"]) for r in runs),
        "iters_per_run": ";".join(str(r["iters"]) for r in runs),
        "stops_per_run": "|".join(",".join(s) for s in rec["stops"]),
        "first_run_stop": ",".join(rec["stops"][0]) if rec["stops"] else "",
        "first_run_hit_maxfevals": bool(rec["stops"]
                                        and "maxfevals" in rec["stops"][0]),
        "real_evals_total": rec["real_total"],
        "real_evals_first_run": real_first,
        "frac_budget_restarts": (rec["real_total"] - real_first) / budget,
        "best_after_first_run": repr(float(best_after_first)),
        "improved_after_first_run": bool(best < best_after_first),
        "fmin_exception": rec["exception"],
        "callback_errors": ";".join(rec["cb_errors"]),
        "seconds": round(secs, 3),
    }


def run_one(task: dict) -> dict:
    import run_b1_sweep as b1
    inst = b1._instances()[task["instance"]]
    b = b1.budget_at(inst.d, task["level"])
    t0 = time.time()
    best, rec = run_restart_cma_instrumented(inst, b, task["seed"],
                                             task["optimizer"] == "BIPOP")
    return _row(inst, task["level"], b, task["optimizer"], task["seed"],
                best, task["stored"], rec, time.time() - t0)


def _stored() -> dict:
    df = pd.read_csv(STORED, float_precision="round_trip")
    df = df[df.optimizer.isin(VARIANTS)]
    return {(r.instance, int(r.level), r.optimizer, int(r.seed)): float(r.best)
            for r in df.itertuples(index=False)}


def _tasks(scope: str, stored: dict) -> list[dict]:
    import run_b1_sweep as b1
    base = [n for n in b1._instances() if not n.startswith("HENYG")]
    assert len(base) == 19, base
    cells = []
    if scope in ("hen", "all"):
        cells += [(n, lv) for n in HEN_CASES for lv in HEN_LEVELS]
    if scope in ("others", "all"):
        cells += [(n, lv) for n in base if n not in HEN_CASES
                  for lv in OTHER_LEVELS]
    return [{"instance": n, "level": lv, "optimizer": o, "seed": s,
             "stored": stored[(n, lv, o, s)]}
            for n, lv in cells for o in VARIANTS for s in range(N_SEEDS)]


def _done_keys() -> set:
    if not (OUT_CSV.exists() and OUT_CSV.stat().st_size > 0):
        return set()
    df = pd.read_csv(OUT_CSV)
    return {(r.instance, int(r.level), r.optimizer, int(r.seed))
            for r in df.itertuples(index=False)}


def execute(scope: str, progress: Path | None,
            only: list[str] | None = None) -> None:
    stored = _stored()
    done = _done_keys()
    tasks = [t for t in _tasks(scope, stored)
             if (t["instance"], t["level"], t["optimizer"], t["seed"])
             not in done and (only is None or t["instance"] in only)]
    import run_b1_sweep as b1
    insts = b1._instances()
    if only is None:
        # lo caro primero (d * nivel) para equilibrar los 3 workers
        tasks.sort(key=lambda t: -(insts[t["instance"]].d * t["level"]
                                   * (4 if t["instance"].startswith("BATCH")
                                      else 1)))
    else:
        # anadido 2026-10-30 tras la fase HEN (maquina compartida con carga
        # ~130): se ejecuta en el orden de --instances (barato primero) para
        # completar casos enteros antes del limite de tiempo; no toca criterios
        tasks.sort(key=lambda t: (only.index(t["instance"]), t["optimizer"],
                                  t["seed"]))
    msg = f"tareas pendientes ({scope}): {len(tasks)} (ya hechas {len(done)})"
    _say(msg, progress)
    new = not (OUT_CSV.exists() and OUT_CSV.stat().st_size > 0)
    fh = open(OUT_CSV, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new:
        w.writeheader()
    t0, nd, nbad = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            w.writerow(row)
            fh.flush()
            nd += 1
            nbad += (not row["reproduces_bitwise"])
            if nd % 30 == 0 or nd == len(tasks):
                el = time.time() - t0
                _say(f"  {nd}/{len(tasks)}  {el/60:.1f} min  "
                     f"ETA {el/nd*(len(tasks)-nd)/60:.1f} min  "
                     f"discrepancias={nbad}", progress)
    fh.close()
    _say(f"COMPLETO {scope}", progress)


def _say(msg: str, progress: Path | None) -> None:
    print(msg, flush=True)
    if progress is not None:
        with open(progress, "a") as fh:
            fh.write(msg + "\n")


def _rng(s: pd.Series) -> list:
    return [int(s.min()), int(s.max())]


def summarize() -> dict:
    import cma
    import scipy
    df = pd.read_csv(OUT_CSV, float_precision="round_trip")
    df = df.sort_values(["family", "instance", "level", "optimizer", "seed"])
    df.to_csv(OUT_CSV, index=False)  # reescribe ordenado (archivo propio)

    # ---------- verificacion bit a bit ----------
    bad = df[~df.reproduces_bitwise.astype(bool)]
    verification = {
        "n_runs_executed": int(len(df)),
        "n_reproduced_bitwise": int(df.reproduces_bitwise.astype(bool).sum()),
        "n_mismatch": int(len(bad)),
        "mismatches": bad[["instance", "level", "optimizer", "seed", "best",
                           "best_stored"]].to_dict("records"),
        "method": "float.hex(best re-ejecutado) == float.hex(best en "
                  "results/v3/b1_sweep.csv leido con float_precision="
                  "'round_trip'), para todas las corridas ejecutadas",
        "n_fmin_exceptions": int((df.fmin_exception.fillna("") != "").sum()),
        "n_callback_errors": int((df.callback_errors.fillna("") != "").sum()),
    }

    # ---------- por (caso, nivel, variante) ----------
    cells = {}
    for (inst, lv, opt), g in df.groupby(["instance", "level", "optimizer"]):
        key = f"{inst}|L{lv}|{opt}"
        pops = g.popsizes.astype(str).str.split(";")
        cells[key] = {
            "instance": inst, "family": g.family.iloc[0],
            "d": int(g.d.iloc[0]), "level": int(lv), "optimizer": opt,
            "budget": int(g.budget.iloc[0]), "n_seeds": int(len(g)),
            "restarts_median": float(g.n_restarts.median()),
            "restarts_range": _rng(g.n_restarts),
            "restarts_counts": {str(k): int(v) for k, v in
                                g.n_restarts.value_counts().sort_index()
                                .items()},
            "n_seeds_with_restart": int((g.n_restarts > 0).sum()),
            "effective_restarts_median":
                float(g.n_restarts_effective.median()),
            "effective_restarts_range": _rng(g.n_restarts_effective),
            "n_seeds_with_small_regime": int(g.any_small_regime.sum()),
            "n_seeds_first_run_hit_maxfevals":
                int(g.first_run_hit_maxfevals.sum()),
            "first_run_popsize": sorted({int(p[0]) for p in pops}),
            "max_popsize_range": [int(min(max(map(int, p)) for p in pops)),
                                  int(max(max(map(int, p)) for p in pops))],
            "real_evals_total_median": float(g.real_evals_total.median()),
            "real_evals_first_run_median":
                float(g.real_evals_first_run.median()),
            "first_run_stop_counts": {k: int(v) for k, v in
                                      g.first_run_stop.value_counts().items()},
            "ADDITIONAL_frac_budget_in_restarts_median":
                float(g.frac_budget_restarts.median()),
            "ADDITIONAL_frac_budget_in_restarts_max":
                float(g.frac_budget_restarts.max()),
            "ADDITIONAL_n_seeds_improved_after_first_run":
                int(g.improved_after_first_run.sum()),
        }

    # ---------- IPOP vs BIPOP por semilla ----------
    p = df.pivot_table(index=["instance", "level", "seed"],
                       columns="optimizer",
                       values=["best_hex", "popsizes", "any_small_regime"],
                       aggfunc="first")
    same_best = p[("best_hex", "IPOP")] == p[("best_hex", "BIPOP")]
    same_pops = p[("popsizes", "IPOP")] == p[("popsizes", "BIPOP")]
    bip_small = p[("any_small_regime", "BIPOP")].astype(bool)
    ident = {}
    for (inst, lv), idx in same_best.groupby(level=[0, 1]).groups.items():
        ident[f"{inst}|L{lv}"] = {
            "n_seeds_identical_best": int(same_best.loc[idx].sum()),
            "n_seeds_identical_popsize_sequence": int(same_pops.loc[idx].sum()),
            "n_seeds_BIPOP_used_small_regime": int(bip_small.loc[idx].sum()),
        }
    # prediccion de la lectura del codigo: sin corrida 'small' en BIPOP,
    # IPOP y BIPOP ejecutan la misma secuencia y deben coincidir bit a bit
    no_small = ~bip_small
    explanation_check = {
        "label": "ADDITIONAL: verificacion empirica de la explicacion de pycma",
        "n_seed_cells_BIPOP_without_small_run": int(no_small.sum()),
        "n_of_those_identical_best_and_popsizes":
            int((no_small & same_best & same_pops).sum()),
        "n_seed_cells_BIPOP_with_small_run": int(bip_small.sum()),
        "n_of_those_identical_best": int((bip_small & same_best).sum()),
    }

    # ---------- lectura pre-declarada ----------
    reading = {"rule": "Si la mediana de reinicios a un nivel es 0 en d=27 "
                       "(HEN_3H3C) y d=75 (HEN_5H5C), el manuscrito no puede "
                       "decir que la ventaja sobrevive a los reinicios a ese "
                       "nivel.",
               "per_case_level": {}, "levels_where_restarts_occurred": {}}
    for inst in HEN_CASES:
        for lv in HEN_LEVELS:
            r = {}
            for opt in VARIANTS:
                c = cells.get(f"{inst}|L{lv}|{opt}")
                if c is None:
                    continue
                r[opt] = {"median": c["restarts_median"],
                          "range": c["restarts_range"],
                          "n_seeds_with_restart": c["n_seeds_with_restart"],
                          "effective_median": c["effective_restarts_median"]}
            if r:
                r["median_zero_both_variants"] = all(
                    r[o]["median"] == 0 for o in VARIANTS if o in r)
                reading["per_case_level"][f"{inst}|L{lv}"] = r
    for inst in sorted(df.instance.unique()):
        g = df[df.instance == inst]
        reading["levels_where_restarts_occurred"][inst] = {
            "any_seed": sorted(int(x) for x in
                               g[g.n_restarts > 0].level.unique()),
            "median_ge_1_IPOP": sorted(
                int(lv) for lv, gg in g[g.optimizer == "IPOP"].groupby("level")
                if gg.n_restarts.median() >= 1),
            "median_ge_1_BIPOP": sorted(
                int(lv) for lv, gg in g[g.optimizer == "BIPOP"].groupby("level")
                if gg.n_restarts.median() >= 1),
        }
    claim = {}
    for lv in HEN_LEVELS:
        zs = [reading["per_case_level"].get(f"{c}|L{lv}", {})
              .get("median_zero_both_variants") for c in ("HEN_3H3C",
                                                         "HEN_5H5C")]
        claim[f"L{lv}"] = {
            "median_zero_at_d27": zs[0], "median_zero_at_d75": zs[1],
            "claim_survives_restarts_supportable": not (zs[0] and zs[1]),
        }
    reading["claim_by_level"] = claim

    done_cells = sorted({(i, int(l)) for i, l in
                         df[["instance", "level"]].drop_duplicates()
                         .itertuples(index=False)})
    import run_b1_sweep as b1
    base = [n for n in b1._instances() if not n.startswith("HENYG")]
    # dentro del alcance pre-declarado: HEN a 1/4/16 y el resto a 16 solo
    in_scope = [(n, lv) for n in base for lv in
                (HEN_LEVELS if n in HEN_CASES else OTHER_LEVELS)]
    skipped = [f"{n}|L{lv}" for n, lv in in_scope if (n, lv) not in done_cells]
    out_of_scope = [f"{n}|L{lv}" for n in base for lv in (1, 4)
                    if n not in HEN_CASES]
    nseeds = df.groupby(["instance", "level", "optimizer"]).seed.nunique()
    partial = sorted(f"{i}|L{l}|{o}" for (i, l, o), v in nseeds.items()
                     if v < N_SEEDS)

    out = {
        "task": "C: conteo de reinicios IPOP/BIPOP (B1)",
        "date": "2026-10-30",
        "script": "run_b1_restart_counts.py",
        "source_runs": "results/v3/b1_sweep.csv",
        "criteria": __doc__.split("CRITERIOS PRE-DECLARADOS")[1]
                    .split("NOTAS DE IMPLEMENTACION")[0].strip(),
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "cma": cma.__version__,
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                "BLAS_threads": 1, "workers": N_WORKERS},
        "protocol": {"seeds": [0, N_SEEDS - 1], "restarts": 9,
                     "incpopsize": 2, "x0": "uniforme en la caja, "
                     "default_rng(seed + 777000), re-muestreado en cada "
                     "reinicio", "sigma0": "median(hi - lo) / 4",
                     "cma_options": "bounds, seed=seed+1, maxfevals=budget, "
                                    "verbose=-9",
                     "budget": "budget_at(d, level) = min(clip(100d, "
                               "[1000, 5000]) * level, 120000)"},
        "timing_estimate_before_run": TIMING_ESTIMATE,
        "scope_executed": [f"{i}|L{l}" for i, l in done_cells],
        "scope_skipped": skipped,
        # (2026-10-30) el motivo solo aplica si quedo algo sin correr; BATCH_P20 a
        # 16x, omitido en la primera tanda por tiempo, se corrio despues.
        "scope_skipped_reason": ("limite de ~90 min de pared en maquina compartida"
                                 if skipped else
                                 "ninguno: BATCH_P20 a 16x, omitido en la primera tanda "
                                 "por tiempo, se corrio despues; todo el alcance se ejecuto"),
        "not_in_predeclared_scope": out_of_scope,
        "scope_partial_cells_lt_30_seeds": partial,
        "verification": verification,
        "cells": cells,
        "ipop_vs_bipop_per_seed": ident,
        "explanation_check": explanation_check,
        "pycma_explanation": PYCMA_EXPLANATION,
        "reading": reading,
        "wall_seconds_sum_of_runs": float(df.seconds.sum()),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str),
                        encoding="utf-8")
    return out


PYCMA_EXPLANATION = {
    "source": "cma 4.4.4, cma/evolution_strategy.py, funcion fmin",
    "points": [
        "Presupuesto por corrida: cada CMAEvolutionStrategy recibe "
        "maxfevals=budget y hereda el contador acumulado (opts['verb_append'] "
        "= es.countevals, linea 5180; countevals inicial = verb_append, linea "
        "1272). La condicion de paro es countevals - 1 >= maxfevals (lineas "
        "4145-4146), asi que maxfevals es un tope TOTAL sobre todas las "
        "corridas, no por corrida.",
        "Fin del bucle de reinicios (lineas 5174-5178): se sale si "
        "irun - runs_with_small > maxrestarts (9) o si 'maxfevals' esta en "
        "es.stop(). Si la primera corrida termina por 'maxfevals', no hay "
        "ningun reinicio, ni en IPOP ni en BIPOP.",
        "IPOP (lineas 4941-4946): en irun>0, popsize = popsize0 * "
        "incpopsize**(irun - runs_with_small) con runs_with_small = 0, es "
        "decir 2*, 4*, ... la poblacion por defecto; sigma0 sin cambio.",
        "BIPOP, irun 0 (lineas 4948-4953): misma poblacion por defecto que "
        "IPOP, contabilizada como 'small'. Tras ella small_i = [e0], "
        "large_i = [] (lineas 5159-5163).",
        "BIPOP, irun 1 (lineas 4955-4974): la corrida es 'small' solo si "
        "sum(small_i) < bipop * max(1, sum(large_i)) = 1 * max(1, 0) = 1; "
        "como e0 >= popsize0 > 1, la segunda corrida es SIEMPRE 'large', con "
        "popsize = popsize0 * 2**(1 - 0), sigma0 sin factor y maxiter = "
        "maxiter0: exactamente la misma configuracion que el primer reinicio "
        "de IPOP. La semilla de cma se incrementa igual en ambas (linea "
        "5183) y el muestreador x0 consume el mismo rng.",
        "BIPOP, irun 2: la primera corrida 'small' (sigma0 * 0.01**U, "
        "popsize aleatorio, maxiter recortado; dos llamadas a "
        "np.random.uniform) solo ocurre si e0 < e1, es decir, si hay un "
        "tercer arranque. Hasta ese punto IPOP y BIPOP ejecutan la misma "
        "secuencia de corridas y por tanto dan el mismo resultado bit a bit.",
        "Consecuencia: IPOP y BIPOP coinciden en toda semilla en la que el "
        "presupuesto se agota en la primera o la segunda corrida (0 o 1 "
        "reinicio), o en general mientras BIPOP no llegue a lanzar una "
        "corrida 'small'.",
    ],
}


def smoke() -> None:
    """Reproduccion rapida en 4 corridas + comprobacion de no-interferencia."""
    import run_b1_sweep as b1
    stored = _stored()
    insts = b1._instances()
    for name, lv, opt, seed in (("HEN_2H2C", 16, "BIPOP", 0),
                                ("HEN_2H2C", 16, "IPOP", 3),
                                ("COL_EASY", 16, "BIPOP", 1),
                                ("HEN_3H3C", 4, "IPOP", 0)):
        i = insts[name]
        b = b1.budget_at(i.d, lv)
        best, rec = run_restart_cma_instrumented(i, b, seed, opt == "BIPOP")
        ref = b1.run_restart_cma(i, b, seed, opt == "BIPOP")
        st = stored[(name, lv, opt, seed)]
        print(f"  {name:9s} L{lv:2d} {opt:5s} s{seed}: runs={len(rec['runs'])}"
              f" pops={[r['popsize'] for r in rec['runs']]}"
              f" regimes={[r['regime'] for r in rec['runs']]}"
              f" evals={[r['real_evals'] for r in rec['runs']]}"
              f" | ==original:{best.hex() == float(ref).hex()}"
              f" ==csv:{best.hex() == float(st).hex()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scope", choices=("hen", "others", "all"))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--progress", type=Path, default=None)
    ap.add_argument("--instances", default=None,
                    help="lista separada por comas; restringe y ordena")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    if args.scope:
        only = args.instances.split(",") if args.instances else None
        execute(args.scope, args.progress, only)
    if args.summarize or args.scope:
        out = summarize()
        v = out["verification"]
        print(f"verificacion: {v['n_reproduced_bitwise']}/"
              f"{v['n_runs_executed']} bit a bit", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
