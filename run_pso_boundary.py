"""TAREA D — Manejo de fronteras en PSO: acumulacion en caras de la caja.

OBJECION DEL ARBITRO
--------------------
`run_baselines.run_pso` recorta las posiciones a la caja (np.clip) sin tocar
la velocidad y usa topologia de mejor global, asi que las particulas se
acumulan en las caras de la caja. Es un sesgo estructural que podria explicar
el ascenso de PSO en problemas de proceso cuyos optimos viven en las cotas.

DISENO PRE-DECLARADO (copiado de la tarea, escrito antes de correr)
------------------------------------------------------------------
(a) Where the best points lie. For the 19 base cases, re-run PSO, CMA-ES and
    DE (30 seeds, standard budget) with a wrapper around make_objective that
    records the argmin point; prove the recorded best values reproduce
    results/v3/baselines_process_30seeds.csv bit for bit for every run.
    Report, per optimizer and family, the mean fraction of coordinates of the
    best point within 1e-9*(hi-lo) of a bound, and the same fraction for the
    best-known point of each instance (the run with the lowest value across
    these three optimizers and 30 seeds).
(b) A PSO variant without face accumulation: identical to run_baselines.run_pso
    (same rng stream, parameters, topology, initialization) except boundary
    handling: a coordinate that leaves the box is reflected back inside
    (x = lo + (lo - x) or hi - (x - hi), then clipped if still outside) and
    that velocity component is negated. Run it on ALL 168 suite instances,
    30 seeds, standard budget. Then recompute, with PSO-reflect replacing PSO
    and every other optimizer unchanged, the process win shares, the cluster
    Welch contrast for PSO (process minus BBOB, BBOB shares unchanged because
    PSO's BBOB runs are kept as stored; state this asymmetry and also report
    the variant where PSO-reflect is compared using only the process side),
    and per base case the median gap of PSO-reflect vs PSO (sign test).

CRITERIOS PRE-DECLARADOS (copiados textualmente)
------------------------------------------------
    Pre-declared criteria: boundary accumulation is judged not to drive the
    main result if, with PSO-reflect, the process PSO share stays above 20%
    and the confirmatory contrast keeps p < 0.05; otherwise report that the
    PSO result depends on boundary handling.

CONCRECIONES OPERATIVAS (fijadas aqui, antes de ver resultados)
---------------------------------------------------------------
- "Process PSO share" = proporcion de victorias de PSO-reflect sobre las 168
  instancias en el campo de 7 optimizadores donde PSO-reflect sustituye a PSO;
  mediana de 30 semillas por instancia; regla de empates identica a
  run_a13_stats (credito 1/k, tol 1e-9*max(1,|min|)).
- "Confirmatory contrast" = welch_t_clusters sobre proporciones de victoria
  por cluster: 19 casos base (proceso, PSO-reflect) frente a 24 funciones
  (BBOB, PSO almacenado con recorte). ASIMETRIA DECLARADA: el lado BBOB
  conserva el PSO con recorte.
- "Variante solo lado proceso" = comparacion PAREADA de las 19 proporciones de
  victoria por cluster de PSO (almacenado) frente a PSO-reflect (cada uno en
  su campo de 7): diferencia media, t pareado y Wilcoxon de rangos con signo.
- "Median gap per base case" = para cada uno de los 19 casos base, mediana
  sobre las 30 semillas de la brecha pareada por semilla
  (f_reflect,s - f_PSO,s) / max(|f_bk|, 1e-12), con f_bk el mejor valor
  conocido de la instancia sobre los 7 optimizadores almacenados y PSO-reflect.
  Test de signos (binomial bilateral, ceros fuera) sobre el signo de esa
  mediana a traves de los 19 casos base. Secundario: test de signos sobre las
  30 semillas dentro de cada caso base, con Holm sobre los 19.
- Punto mejor conocido en (a): entre las 90 corridas (3 optimizadores x 30
  semillas) se toma la de menor valor; ante empate exacto, la primera en el
  orden PSO, CMA-ES, DE y semilla ascendente (se reportan los empates).
- Familia = `inst.domain` (STHE, HEN, COLUMN, REACTOR, FLASH, BATCH). La
  media por familia promedia todas las corridas (casos base x 30 semillas).
- Los 3 controles HENYG NO son miembros de la suite y quedan fuera.

LECTURAS ADICIONALES (NO pre-declaradas; etiquetadas como tales en el JSON)
---------------------------------------------------------------------------
- Tolerancias de cota mas laxas (1e-6, 1e-3, 1e-2 del rango) y fraccion solo
  sobre coordenadas continuas (STHE tiene 5 enteras).
- Fraccion media de coordenadas en una cara sobre TODOS los puntos evaluados
  (mide la acumulacion directamente), para PSO con recorte y PSO-reflect.
- Contraste simetrico: PSO-reflect tambien sobre las 1080 instancias BBOB
  (30 semillas), para quitar la asimetria; sus filas van al mismo CSV con
  domain=BBOB. Tau de Kendall (sin random) como estimacion puntual.

VERIFICACION (regla 4)
----------------------
- (a): cada valor devuelto por rb.run_pso/run_cmaes/run_de con el envoltorio
  registrador debe ser IGUAL (==) al del CSV almacenado, en las 1710 corridas.
  Ademas se re-evalua inst.fn en el argmin registrado (debe dar el mismo valor).
- (b): la reimplementacion run_pso_bh(..., "clip") debe reproducir bit a bit
  el PSO almacenado en la muestra 168 instancias x semillas 0..4 de proceso
  (y 1080 x semillas 0..4 de BBOB, lectura adicional; ver CLIP_SEEDS). Esto
  prueba que PSO-reflect difiere de PSO solo
  en el manejo de fronteras. Si alguna falla, el script se detiene sin
  calcular estadisticas.

Salidas: results/v3/pso_boundary.json, results/v3/pso_reflect_30seeds.csv.

Uso:
  export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
         MKL_NUM_THREADS=1 PYTHONHASHSEED=12345
  ~/.venvs/la1/bin/python run_pso_boundary.py --smoke   # muestra pequena
  ~/.venvs/la1/bin/python run_pso_boundary.py --test-dir DIR   # pipeline, semilla 0
  ~/.venvs/la1/bin/python run_pso_boundary.py --cache RAW.pkl  # corrida completa
  ~/.venvs/la1/bin/python run_pso_boundary.py --cache RAW.pkl --analyze-only
  ~/.venvs/la1/bin/python run_pso_boundary.py --cache RAW.pkl --export-runs
  ~/.venvs/la1/bin/python run_pso_boundary.py --analyze     # desde results/v3, sin pickle

REGISTROS POR CORRIDA (2026-10-30, tras la verificacion independiente)
---------------------------------------------------------------------
El pickle de resultados crudos vivia fuera del proyecto, asi que el JSON no se
podia regenerar desde results/. --export-runs escribe esos registros en
results/v3/pso_boundary_runs_{a,b,c}.csv.gz (x y frac_bound_extra como JSON,
flotantes en repr, que se leen de vuelta sin perdida) y la duracion y fecha de
la corrida en pso_boundary_runs_meta.json. --analyze lee esos archivos y
reproduce pso_boundary.json y pso_reflect_30seeds.csv. No cambia nada del
diseno, los criterios ni el analisis.

Nota de ejecucion (2026-10-30): la primera corrida completa (79 min, maquina
compartida) termino las simulaciones y fallo en el analisis por un error de
codigo (columna llamada "eq", que choca con DataFrame.eq) antes de escribir
nada. Se corrigio el error, se agrego el cache de resultados crudos y se
repitio la corrida completa. Diseno y criterios no cambiaron.
"""
from __future__ import annotations

# CRITICO (incidente 2026-07-31): fijar UN hilo BLAS por proceso ANTES de
# importar numpy. Con spawn, este modulo se re-importa en cada worker, asi que
# el env llega antes que numpy tambien alli.
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import run_baselines as rb
from run_v3_baselines import BBOB_DIMS, BBOB_IIDS, _family_map

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT_JSON = V3 / "pso_boundary.json"
OUT_CSV = V3 / "pso_reflect_30seeds.csv"
COLS = ("instance", "domain", "d", "budget", "optimizer", "seed", "best")
N_SEEDS = 30
N_WORKERS = 3
TOL_BOUND = 1e-9                       # pre-declarado, relativo a (hi - lo)
TOL_EXTRA = (1e-6, 1e-3, 1e-2)         # lectura adicional
# Muestra de verificacion del PSO-clip reimplementado en (b). La primera
# corrida (abortada en el analisis) lo corria en las 30 semillas; por tiempo de
# maquina compartida se reduce a 0..4 (840 corridas de proceso + 5400 BBOB).
# Las 30 semillas de rb.run_pso quedan verificadas en (a) para los 19 casos base.
CLIP_SEEDS = frozenset(range(5))
FAMS = ("sthe", "hen", "column", "reactor", "flash", "batch")
FAM_LABEL = {"sthe": "STHE", "hen": "HEN", "column": "COLUMN",
             "reactor": "REACTOR", "flash": "FLASH", "batch": "BATCH"}
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
OPTS_A = ["PSO", "CMA-ES", "DE"]

# make_objective ORIGINAL, capturado al importar (antes de cualquier parche).
_ORIG_MAKE = rb.make_objective
_LAST: dict = {"count": 0}


# ======================================================================
# Envoltorio registrador
# ======================================================================
def make_objective_rec(inst, budget: int):
    """Envuelve rb.make_objective SIN alterar su comportamiento.

    Llama al f original y, solo si la evaluacion consumio presupuesto,
    registra (i) el punto recortado que realmente se evaluo cuando mejora el
    mejor valor (argmin) y (ii) cuantas coordenadas de ese punto estan en una
    cara (tol 1e-9*(hi-lo)). No consume RNG ni modifica x.
    """
    f0, st = _ORIG_MAKE(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    tol = TOL_BOUND * (hi - lo)
    st["xbest"] = None
    st["n_face"] = 0
    st["n_eval_rec"] = 0

    def f(x):
        prev_n, prev_best = st["n"], st["best"]
        val = f0(x)
        if st["n"] > prev_n:                       # evaluacion real
            xc = np.clip(np.asarray(x, float), lo, hi)   # = lo que vio inst.fn
            st["n_eval_rec"] += 1
            st["n_face"] += int(np.count_nonzero((xc - lo <= tol) |
                                                 (hi - xc <= tol)))
            if st["best"] < prev_best:
                st["xbest"] = xc
        return val

    _LAST["st"] = st
    _LAST["count"] += 1
    return f, st


def _patch_rb() -> None:
    """Los run_* de run_baselines buscan make_objective como global del modulo."""
    if rb.make_objective is not make_objective_rec:
        rb.make_objective = make_objective_rec


# ======================================================================
# PSO con manejo de fronteras configurable
# ======================================================================
def run_pso_bh(inst, budget, seed, boundary: str):
    """Copia linea a linea de rb.run_pso; solo cambia el manejo de fronteras.

    boundary="clip": X = clip(X + V) sin tocar V (el original).
    boundary="reflect": la coordenada que sale se refleja hacia dentro
    (lo + (lo - x) o hi - (x - hi)), se recorta si aun queda fuera, y esa
    componente de la velocidad cambia de signo. No consume RNG adicional.
    """
    rng = np.random.default_rng(seed)
    f, st = make_objective_rec(inst, budget)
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
        if boundary == "clip":
            X = np.clip(X + V, lo, hi)
        elif boundary == "reflect":
            Xn = X + V
            below, above = Xn < lo, Xn > hi
            Xn = np.where(below, lo + (lo - Xn), Xn)
            Xn = np.where(above, hi - (Xn - hi), Xn)
            X = np.clip(Xn, lo, hi)
            V = np.where(below | above, -V, V)
        else:
            raise ValueError(boundary)
        for i in range(npart):
            if st["n"] >= budget:
                break
            val = f(X[i])
            if val < pf[i]:
                pf[i], P[i] = val, X[i].copy()
        g = P[int(np.argmin(pf))].copy()
    return st["best"]


def _at_bound(x, lo, hi, rel):
    tol = rel * (hi - lo)
    return (x - lo <= tol) | (hi - x <= tol)


# ======================================================================
# Tareas (se ejecutan en workers)
# ======================================================================
def task_a(task: dict):
    """(a): re-corre rb.run_pso / run_cmaes / run_de con el registrador."""
    _patch_rb()
    inst = _family_map(task["family"])[task["instance"]]
    b = rb.budget_for(inst.d)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    cont = np.array([t != "int" for t in inst.var_types])
    fn = rb.OPTIMIZERS[task["optimizer"]]
    out = []
    for seed in task["seeds"]:
        c0 = _LAST["count"]
        best = fn(inst, b, seed)
        assert _LAST["count"] == c0 + 1, "make_objective no se llamo una vez"
        st = _LAST["st"]
        xb = st["xbest"]
        y, _ = inst.fn(xb)
        reeval = float(y) if np.isfinite(y) else rb.BARRIER
        ab = _at_bound(xb, lo, hi, TOL_BOUND)
        out.append({
            "instance": task["instance"], "family": inst.domain,
            "optimizer": task["optimizer"], "seed": seed, "d": inst.d,
            "best": float(best), "st_best": float(st["best"]),
            "reeval": reeval, "x": xb.tolist(),
            "frac_bound": float(ab.mean()),
            "frac_bound_extra": {str(t): float(_at_bound(xb, lo, hi, t).mean())
                                 for t in TOL_EXTRA},
            "frac_bound_cont": float(ab[cont].mean()) if cont.any() else None,
            "n_lo": int(np.count_nonzero(xb - lo <= TOL_BOUND * (hi - lo))),
            "n_hi": int(np.count_nonzero(hi - xb <= TOL_BOUND * (hi - lo))),
            "face_eval_frac": st["n_face"] / (st["n_eval_rec"] * inst.d),
            "n_eval": st["n_eval_rec"]})
    return task, out


def task_b(task: dict):
    """(b): PSO clip (verificacion) y PSO-reflect sobre una instancia."""
    if task["kind"] == "bbob":
        from la1.portfolio.bbob import load_bbob
        inst = load_bbob(task["fid"], task["d"], task["iid"])
    else:
        inst = _family_map(task["family"])[task["instance"]]
    b = rb.budget_for(inst.d)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    out = []
    for seed in task["seeds"]:
        rec = {"instance": task["instance"], "domain": inst.domain,
               "d": inst.d, "budget": b, "seed": seed,
               "best_clip": np.nan, "frac_bound_clip": np.nan,
               "face_eval_frac_clip": np.nan}
        # clip (verificacion) solo en la muestra CLIP_SEEDS; reflect siempre
        modes = ("clip", "reflect") if seed in CLIP_SEEDS else ("reflect",)
        for mode in modes:
            best = run_pso_bh(inst, b, seed, mode)
            st = _LAST["st"]
            rec[f"best_{mode}"] = float(best)
            rec[f"frac_bound_{mode}"] = float(
                _at_bound(st["xbest"], lo, hi, TOL_BOUND).mean())
            rec[f"face_eval_frac_{mode}"] = (st["n_face"] /
                                             (st["n_eval_rec"] * inst.d))
        out.append(rec)
    return task, out


def run_any(task: dict):
    return task_a(task) if task["kind"] == "a" else task_b(task)


# ======================================================================
# Estadistica (copiada de run_a13_stats para no ejecutar ese script)
# ======================================================================
def frac_wins(med):
    """Matriz instancia x optimizador con credito 1/k ante empates."""
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


def cluster_props(W, col, clus):
    s = pd.Series(W[col].values, index=clus)
    return s.groupby(level=0).mean()


def welch_with_ci(pp, pb):
    from la1.stats import welch_t_clusters
    r = welch_t_clusters(np.asarray(pp), np.asarray(pb))
    if np.isfinite(r["t"]) and r["t"] != 0:
        se = r["diff"] / r["t"]
        q = sps.t.ppf(0.975, r["df"])
        r["ci95"] = [r["diff"] - q * se, r["diff"] + q * se]
    return r


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _clean(o):
    """numpy -> tipos JSON; NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ======================================================================
# Enumeracion
# ======================================================================
def enumerate_all(seeds):
    proc = []                                     # (family, name)
    for fam in FAMS:
        proc += [(fam, n) for n in _family_map(fam)]
    stored = pd.read_csv(V3 / "baselines_process_30seeds.csv",
                         float_precision="round_trip")
    suite = set(stored.instance.unique()) - {
        n for n in stored.instance.unique() if n.startswith("HENYG")}
    assert {n for _, n in proc} == suite and len(suite) == 164, \
        "las 164 instancias no coinciden con el CSV almacenado"
    base = [(f, n) for f, n in proc if "_v" not in n]
    assert len(base) == 19
    ta = [{"kind": "a", "family": f, "instance": n, "optimizer": o,
           "seeds": seeds, "d": _family_map(f)[n].d}
          for f, n in base for o in OPTS_A]
    tb = [{"kind": "process", "family": f, "instance": n, "seeds": seeds,
           "d": _family_map(f)[n].d} for f, n in proc]
    tc = [{"kind": "bbob", "fid": fid, "iid": iid, "d": d, "seeds": seeds,
           "instance": f"BBOB_f{fid:02d}_i{iid}_d{d}"}
          for fid in range(1, 25) for iid in BBOB_IIDS for d in BBOB_DIMS]
    return ta, tb, tc


def _cost(t):
    # BATCH es la familia cara por evaluacion; luego por presupuesto.
    heavy = 1e6 if t.get("family") == "batch" else 0.0
    bb = -1e7 if t["kind"] == "bbob" else 0.0
    return heavy + bb + rb.budget_for(t["d"]) * (2 if t["kind"] != "a" else 1)


# ======================================================================
# Smoke
# ======================================================================
def smoke() -> None:
    stored = pd.read_csv(V3 / "baselines_process_30seeds.csv",
                         float_precision="round_trip")
    sb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv",
                     float_precision="round_trip")
    ref = stored.set_index(["instance", "optimizer", "seed"]).best
    refb = sb.set_index(["instance", "optimizer", "seed"]).best
    ok = True
    for fam, n in (("sthe", "STHE_CASE1"), ("hen", "HEN_2H2C")):
        for o in OPTS_A:
            _, rows = task_a({"kind": "a", "family": fam, "instance": n,
                              "optimizer": o, "seeds": [0, 1]})
            for r in rows:
                e = r["best"] == ref[(n, o, r["seed"])]
                ok &= e and r["reeval"] == r["best"]
                print(f"  (a) {n:12s} {o:7s} s={r['seed']} eq={e} "
                      f"reeval_eq={r['reeval'] == r['best']} "
                      f"frac={r['frac_bound']:.3f}")
    for t in ({"kind": "process", "family": "column",
               "instance": "COL_EASY_v00", "seeds": [0, 1]},
              {"kind": "process", "family": "hen", "instance": "HEN_3H3C",
               "seeds": [0, 1]},
              {"kind": "bbob", "fid": 16, "iid": 2, "d": 12,
               "instance": "BBOB_f16_i2_d12", "seeds": [0, 1]}):
        _, rows = task_b(t)
        src = refb if t["kind"] == "bbob" else ref
        for r in rows:
            e = r["best_clip"] == src[(t["instance"], "PSO", r["seed"])]
            ok &= e
            print(f"  (b) {t['instance']:16s} s={r['seed']} clip_eq={e} "
                  f"clip={r['best_clip']:.6g} reflect={r['best_reflect']:.6g} "
                  f"face_clip={r['face_eval_frac_clip']:.3f} "
                  f"face_refl={r['face_eval_frac_reflect']:.3f}")
    print("SMOKE", "PASS" if ok else "FAIL")


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", default=None,
                    help="pickle de resultados crudos (fuera de la carpeta "
                         "compartida); se escribe tras las corridas")
    ap.add_argument("--analyze-only", action="store_true",
                    help="no corre: carga --cache y solo analiza")
    ap.add_argument("--export-runs", action="store_true",
                    help="carga --cache y escribe los registros por corrida en results/v3")
    ap.add_argument("--analyze", action="store_true",
                    help="no corre: analiza desde los registros de results/v3")
    ap.add_argument("--test-dir", default=None,
                    help="prueba del pipeline completo con la semilla 0; "
                         "las salidas van a este directorio, no a results/v3")
    args = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "12345":
        print("AVISO: PYTHONHASHSEED no es 12345", flush=True)
    if args.smoke:
        smoke()
        return

    global OUT_JSON, OUT_CSV
    seeds = list(range(N_SEEDS))
    if args.test_dir:
        seeds = [0]
        OUT_JSON = Path(args.test_dir) / "pso_boundary_TEST.json"
        OUT_CSV = Path(args.test_dir) / "pso_reflect_TEST.csv"

    import pickle
    if args.export_runs:
        with open(args.cache, "rb") as fh:
            raw = pickle.load(fh)
        export_runs(raw)
        return
    if args.analyze:
        raw = load_runs()
        analyze(raw["a"], raw["b"], raw["c"], raw["wall"], raw["seeds"])
        return
    if args.analyze_only:
        with open(args.cache, "rb") as fh:
            raw = pickle.load(fh)
        analyze(raw["a"], raw["b"], raw["c"], raw["wall"], raw["seeds"])
        return
    res_a, res_b, res_c, wall = run_all(seeds)
    if args.cache:
        with open(args.cache, "wb") as fh:
            pickle.dump({"a": res_a, "b": res_b, "c": res_c, "wall": wall,
                         "seeds": seeds}, fh)
        print(f"cache escrito: {args.cache}", flush=True)
    analyze(res_a, res_b, res_c, wall, seeds)


RUNS = {k: V3 / f"pso_boundary_runs_{k}.csv.gz" for k in ("a", "b", "c")}
RUNS_META = V3 / "pso_boundary_runs_meta.json"
JSON_COLS = ("x", "frac_bound_extra")
RUN_DATE = "2026-10-30"


def export_runs(raw) -> None:
    for k in ("a", "b", "c"):
        df = pd.DataFrame(raw[k])
        for c in JSON_COLS:
            if c in df:
                df[c] = df[c].map(json.dumps)
        df.to_csv(RUNS[k], index=False, compression={"method": "gzip", "mtime": 0})
    RUNS_META.write_text(json.dumps({"wall_seconds": raw["wall"], "seeds": raw["seeds"],
                                     "date": RUN_DATE}, indent=2), encoding="utf-8")
    back = load_runs()
    for k in ("a", "b", "c"):
        assert pd.DataFrame(back[k]).equals(pd.DataFrame(raw[k])), k
    print("registros escritos y releidos sin perdida:", *(str(p.name) for p in RUNS.values()))


def load_runs() -> dict:
    out = {}
    for k in ("a", "b", "c"):
        df = pd.read_csv(RUNS[k], float_precision="round_trip")
        for c in JSON_COLS:
            if c in df:
                df[c] = df[c].map(json.loads)
        out[k] = df.to_dict(orient="records")
    meta = json.loads(RUNS_META.read_text())
    out["wall"], out["seeds"] = meta["wall_seconds"], meta["seeds"]
    return out


def run_all(seeds):
    ta, tb, tc = enumerate_all(seeds)
    tasks = sorted(ta + tb + tc, key=_cost, reverse=True)
    print(f"tareas: (a) {len(ta)}, (b) proceso {len(tb)}, BBOB adicional "
          f"{len(tc)}; workers={N_WORKERS}", flush=True)

    res_a, res_b, res_c = [], [], []
    t0, ndone = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(run_any, t) for t in tasks]
        for fut in as_completed(futs):
            task, rows = fut.result()
            {"a": res_a, "process": res_b, "bbob": res_c}[task["kind"]].extend(rows)
            ndone += 1
            if ndone % 25 == 0 or ndone == len(tasks):
                el = time.time() - t0
                print(f"  {ndone}/{len(tasks)} tareas  {el/60:.1f} min  "
                      f"ETA {el/ndone*(len(tasks)-ndone)/60:.1f} min", flush=True)
    wall = time.time() - t0
    return res_a, res_b, res_c, wall


def analyze(res_a, res_b, res_c, wall, seeds) -> None:
    A = pd.DataFrame(res_a)
    B = pd.DataFrame(res_b)
    C = pd.DataFrame(res_c)
    srange = f"semillas {min(seeds)}..{max(seeds)}"

    # ------------------------------------------------------------------
    # Verificacion bit a bit (regla 4)
    # ------------------------------------------------------------------
    stored_all = pd.read_csv(V3 / "baselines_process_30seeds.csv",
                             float_precision="round_trip")
    pr = stored_all[~stored_all.instance.str.startswith("HENYG")]
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv",
                     float_precision="round_trip")
    ref = pr.set_index(["instance", "optimizer", "seed"]).best
    refb = bb.set_index(["instance", "optimizer", "seed"]).best

    A["stored"] = [ref[(i, o, s)] for i, o, s in
                   zip(A.instance, A.optimizer, A.seed)]
    # OJO: no nombrar una columna "eq" (choca con el metodo DataFrame.eq).
    A["match"] = A.best == A.stored
    A["match_st"] = A.best == A.st_best
    A["match_reeval"] = A.reeval == A.best
    B["stored_pso"] = [ref[(i, "PSO", s)] for i, s in zip(B.instance, B.seed)]
    B["match"] = B.best_clip == B.stored_pso
    C["stored_pso"] = [refb[(i, "PSO", s)] for i, s in zip(C.instance, C.seed)]
    C["match"] = C.best_clip == C.stored_pso
    Bc, Cc = B[B.best_clip.notna()], C[C.best_clip.notna()]

    def _chk(df, a, b):
        d = (df[a] - df[b]).abs()
        return {"n_runs": int(len(df)),
                "n_bitwise_equal": int(df["match"].sum()),
                "max_abs_diff": float(d.max())}

    check = {
        "a_recorder_vs_stored": {
            **_chk(A, "best", "stored"),
            "sample": f"19 casos base x {{PSO, CMA-ES, DE}} x {srange}",
            "n_state_best_equal": int(A["match_st"].sum()),
            "n_reeval_at_argmin_equal": int(A["match_reeval"].sum()),
            "mismatches": A.loc[~A["match"], ["instance", "optimizer", "seed",
                                              "best", "stored"]]
                           .to_dict("records")[:20]},
        "b_pso_clip_reimpl_vs_stored_process": {
            **_chk(Bc, "best_clip", "stored_pso"),
            "sample": "164 instancias de la suite x semillas "
                      f"{sorted(set(Bc.seed))}"},
        "c_pso_clip_reimpl_vs_stored_bbob_additional": {
            **_chk(Cc, "best_clip", "stored_pso"),
            "sample": "1080 instancias BBOB x semillas "
                      f"{sorted(set(Cc.seed))}"},
    }
    passed = bool(A["match"].all() and Bc["match"].all() and
                  Cc["match"].all() and len(Bc) > 0 and len(Cc) > 0)
    check["status"] = "PASS" if passed else "FAIL"
    print(json.dumps(check, indent=2, default=str), flush=True)

    out: dict = {"date": RUN_DATE,
                 "script": "run_pso_boundary.py",
                 "task": "D (referee: PSO clip without velocity reset)",
                 "criteria_predeclared": (
                     "boundary accumulation is judged not to drive the main "
                     "result if, with PSO-reflect, the process PSO share stays "
                     "above 20% and the confirmatory contrast keeps p < 0.05; "
                     "otherwise report that the PSO result depends on boundary "
                     "handling."),
                 "n_seeds": len(seeds), "n_workers": N_WORKERS,
                 "wall_minutes": round(wall / 60, 2),
                 "instrumentation_check": check}
    if not passed:
        out["status"] = "ABORTED: instrumentation check failed; no statistics"
        OUT_JSON.write_text(json.dumps(_clean(out), indent=2), encoding="utf-8")
        print("ABORTADO: la verificacion bit a bit fallo", flush=True)
        sys.exit(1)

    # ------------------------------------------------------------------
    # CSV de PSO-reflect (proceso primero; BBOB adicional despues)
    # ------------------------------------------------------------------
    rows_csv = []
    for df in (B.sort_values(["domain", "instance", "seed"]),
               C.sort_values(["instance", "seed"])):
        for r in df.itertuples():
            rows_csv.append((r.instance, r.domain, int(r.d), int(r.budget),
                             "PSO-reflect", int(r.seed), float(r.best_reflect)))
    with open(OUT_CSV, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(COLS)
        wr.writerows(rows_csv)

    # ------------------------------------------------------------------
    # (a) Donde estan los mejores puntos
    # ------------------------------------------------------------------
    fam_order = [FAM_LABEL[f] for f in FAMS]
    pa: dict = {"tol_rel": TOL_BOUND,
                "definition": "mean over runs (base cases x 30 seeds) of the "
                              "fraction of coordinates of the recorded argmin "
                              "within 1e-9*(hi-lo) of lo or hi"}
    by_of = A.groupby(["optimizer", "family"]).frac_bound.mean().unstack()
    pa["frac_bound_by_optimizer_family"] = {
        o: {f: float(by_of.loc[o, f]) for f in fam_order} for o in OPTS_A}
    pa["frac_bound_by_optimizer_all19"] = {
        o: float(A[A.optimizer == o].groupby("instance").frac_bound.mean().mean())
        for o in OPTS_A}

    order_key = {o: k for k, o in enumerate(OPTS_A)}
    A["_ok"] = A.optimizer.map(order_key)
    bk_rows = {}
    for inst_name, g in A.groupby("instance"):
        g = g.sort_values(["_ok", "seed"])
        vmin = g.best.min()
        tied = g[g.best == vmin]
        r = tied.iloc[0]
        all7_min = float(pr[pr.instance == inst_name].best.min())
        bk_rows[inst_name] = {
            "family": r.family, "d": int(r.d), "value": float(vmin),
            "found_by": r.optimizer, "seed": int(r.seed),
            "n_runs_tied_at_min": int(len(tied)),
            "tied_frac_range": [float(tied.frac_bound.min()),
                                float(tied.frac_bound.max())],
            "frac_bound": float(r.frac_bound),
            "n_coords_at_lo": int(r.n_lo), "n_coords_at_hi": int(r.n_hi),
            "frac_bound_extra": r.frac_bound_extra,
            "frac_bound_cont_only": r.frac_bound_cont,
            "equals_stored_min_over_7_optimizers": bool(vmin == all7_min),
            "stored_min_over_7_optimizers": all7_min,
            "x": r.x}
    pa["best_known_point"] = {
        "frac_bound_by_family": {
            f: float(np.mean([v["frac_bound"] for v in bk_rows.values()
                              if v["family"] == f])) for f in fam_order},
        "frac_bound_all19": float(np.mean([v["frac_bound"]
                                           for v in bk_rows.values()])),
        "found_by_counts": {o: int(sum(v["found_by"] == o
                                       for v in bk_rows.values()))
                            for o in OPTS_A},
        "per_base_case": bk_rows}
    per_case = A.groupby(["instance", "optimizer"]).frac_bound.mean().unstack()
    pa["per_base_case_mean_frac_bound"] = {
        i: {o: float(per_case.loc[i, o]) for o in OPTS_A} for i in per_case.index}
    pa["per_base_case_median_best"] = {
        i: {o: float(A[(A.instance == i) & (A.optimizer == o)].best.median())
            for o in OPTS_A} for i in per_case.index}
    # lecturas adicionales
    extra = {}
    for t in TOL_EXTRA:
        col = A.frac_bound_extra.map(lambda d: d[str(t)])
        tab = A.assign(v=col).groupby(["optimizer", "family"]).v.mean().unstack()
        extra[str(t)] = {o: {f: float(tab.loc[o, f]) for f in fam_order}
                         for o in OPTS_A}
        extra[str(t)]["best_known"] = {
            f: float(np.mean([bk_rows[i]["frac_bound_extra"][str(t)]
                              for i in bk_rows if bk_rows[i]["family"] == f]))
            for f in fam_order}
    sthe = A[A.family == "STHE"]
    pa["additional_not_predeclared"] = {
        "looser_tolerances": extra,
        "cont_only_STHE": {o: float(sthe[sthe.optimizer == o].frac_bound_cont.mean())
                           for o in OPTS_A},
        "face_fraction_over_all_evaluated_points": {
            o: {f: float(v) for f, v in A[A.optimizer == o]
                .groupby("family").face_eval_frac.mean().reindex(fam_order).items()}
            for o in OPTS_A}}

    # ------------------------------------------------------------------
    # (b) PSO-reflect en el campo de 7
    # ------------------------------------------------------------------
    med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)
    clus_p = Wp.index.str.split("_v").str[0]
    clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)

    # reproduccion de stats_v3.json (control de la estadistica)
    sv3 = json.loads((V3 / "stats_v3.json").read_text())
    pp0 = cluster_props(Wp, "PSO", clus_p)
    pb0 = cluster_props(Wb, "PSO", clus_b)
    w0 = welch_with_ci(pp0.values, pb0.values)
    from la1.stats import studentized_permutation
    sp0 = studentized_permutation(pp0.values, pb0.values, n_perm=10_000,
                                  rng=np.random.default_rng(20260801))
    out["stats_reproduction_check"] = {
        "proc_share_PSO_recomputed": float(Wp["PSO"].mean()),
        "proc_share_PSO_stats_v3": sv3["a1"]["PSO"]["proc_frac"],
        "bbob_share_PSO_recomputed": float(Wb["PSO"].mean()),
        "bbob_share_PSO_stats_v3": sv3["a1"]["PSO"]["bbob_frac"],
        "welch_p_recomputed": w0["p"],
        "welch_p_stats_v3": sv3["a1"]["PSO"]["welch"]["p"],
        "stud_perm_p_recomputed": sp0["p"],
        "stud_perm_p_stats_v3": sv3["a1"]["PSO"]["stud_perm"]["p"],
        "all_shares_equal": bool(all(
            float(Wp[o].mean()) == sv3["a1"][o]["proc_frac"] and
            float(Wb[o].mean()) == sv3["a1"][o]["bbob_frac"] for o in OPTS))}

    med_r = B.groupby("instance").best_reflect.median()
    med_p2 = med_p.copy()
    med_p2["PSO"] = med_r.reindex(med_p2.index)
    assert med_p2["PSO"].notna().all()
    Wp2 = frac_wins(med_p2)
    pp2 = cluster_props(Wp2, "PSO", clus_p)
    w2 = welch_with_ci(pp2.values, pb0.values)
    sp2 = studentized_permutation(pp2.values, pb0.values, n_perm=10_000,
                                  rng=np.random.default_rng(20260801))
    pb_ = {}
    pb_["win_shares_process_stored"] = {o: float(Wp[o].mean()) for o in OPTS}
    pb_["win_shares_process_with_reflect"] = {
        ("PSO-reflect" if o == "PSO" else o): float(Wp2[o].mean()) for o in OPTS}
    pb_["ties_process_with_reflect"] = int((Wp2.max(axis=1) < 1.0).sum())
    pb_["win_counts_by_family_with_reflect"] = json.loads(
        Wp2.assign(fam=pr.drop_duplicates("instance").set_index("instance")
                   .domain.reindex(Wp2.index).values)
        .groupby("fam")[OPTS].sum().round(4).to_json())
    pb_["win_counts_by_family_stored"] = json.loads(
        Wp.assign(fam=pr.drop_duplicates("instance").set_index("instance")
                  .domain.reindex(Wp.index).values)
        .groupby("fam")[OPTS].sum().round(4).to_json())
    pb_["confirmatory_welch_asymmetric"] = {
        "description": "process cluster win fractions of PSO-reflect (19 base "
                       "cases) minus BBOB cluster win fractions of stored "
                       "clip-PSO (24 functions)",
        "asymmetry": "BBOB side keeps the stored clip-PSO runs; the two sides "
                     "use different boundary handling",
        "process_cluster_mean": float(pp2.mean()),
        "bbob_cluster_mean": float(pb0.mean()),
        **w2,
        "stud_perm_descr": sp2,
        "stored_reference": {"welch": w0, "stud_perm_p": sp0["p"]}}
    # Variante solo lado proceso: pareada por cluster
    dpair = pp2.values - pp0.values
    try:
        wx = sps.wilcoxon(pp2.values, pp0.values)
        wx_r = {"stat": float(wx.statistic), "p": float(wx.pvalue)}
    except ValueError as e:
        wx_r = {"error": str(e)}
    tt = sps.ttest_rel(pp2.values, pp0.values)
    pb_["process_only_paired"] = {
        "description": "19 base-case cluster win fractions: PSO-reflect (field "
                       "with PSO-reflect replacing PSO) vs stored PSO (stored "
                       "field); paired over clusters",
        "mean_cluster_frac_reflect": float(pp2.mean()),
        "mean_cluster_frac_pso": float(pp0.mean()),
        "mean_diff": float(dpair.mean()),
        "n_up": int((dpair > 0).sum()), "n_down": int((dpair < 0).sum()),
        "n_same": int((dpair == 0).sum()),
        "paired_t": {"t": float(tt.statistic), "p": float(tt.pvalue),
                     "df": len(dpair) - 1},
        "wilcoxon": wx_r,
        "per_cluster": {c: {"pso": float(pp0[c]), "reflect": float(pp2[c])}
                        for c in pp0.index}}

    # Brechas por caso base
    allp = pd.concat([pr[["instance", "best"]],
                      B[["instance", "best_reflect"]]
                      .rename(columns={"best_reflect": "best"})])
    bk8 = allp.groupby("instance").best.min()
    B["bk8"] = B.instance.map(bk8)
    B["den"] = B.bk8.abs().clip(lower=1e-12)
    B["pair_gap"] = (B.best_reflect - B.stored_pso) / B.den
    B["gap_reflect"] = (B.best_reflect - B.bk8) / B.den
    B["gap_pso"] = (B.stored_pso - B.bk8) / B.den
    base_names = sorted(n for n in B.instance.unique() if "_v" not in n)
    per = {}
    p_seed = []
    for n in base_names:
        g = B[B.instance == n]
        k_better = int((g.pair_gap < 0).sum())
        k_worse = int((g.pair_gap > 0).sum())
        nz = k_better + k_worse
        p_s = float(sps.binomtest(k_better, nz, 0.5).pvalue) if nz else 1.0
        p_seed.append(p_s)
        per[n] = {"family": g.domain.iloc[0],
                  "median_paired_gap": float(g.pair_gap.median()),
                  "median_gap_to_bk_pso": float(g.gap_pso.median()),
                  "median_gap_to_bk_reflect": float(g.gap_reflect.median()),
                  "median_best_pso": float(g.stored_pso.median()),
                  "median_best_reflect": float(g.best_reflect.median()),
                  "seeds_reflect_better": k_better,
                  "seeds_reflect_worse": k_worse,
                  "seeds_equal": int(len(g) - nz),
                  "sign_test_seeds_p": p_s,
                  # clip: de las 30 corridas rb.run_pso de (a)
                  "frac_bound_best_clip": float(
                      A[(A.instance == n) & (A.optimizer == "PSO")]
                      .frac_bound.mean()),
                  "frac_bound_best_reflect": float(g.frac_bound_reflect.mean()),
                  "face_eval_frac_clip": float(
                      A[(A.instance == n) & (A.optimizer == "PSO")]
                      .face_eval_frac.mean()),
                  "face_eval_frac_reflect": float(g.face_eval_frac_reflect.mean())}
    for n, padj in zip(base_names, holm(p_seed)):
        per[n]["sign_test_seeds_p_holm19"] = float(padj)
    meds = np.array([per[n]["median_paired_gap"] for n in base_names])
    kb, kw = int((meds < 0).sum()), int((meds > 0).sum())
    pb_["per_base_case_gap"] = {
        "definition": "median over 30 seeds of (f_reflect,s - f_PSO,s) / "
                      "max(|f_bk|,1e-12); f_bk = min over 7 stored optimizers "
                      "and PSO-reflect; negative = PSO-reflect better",
        "per_case": per,
        "sign_test_19": {"n_reflect_better": kb, "n_reflect_worse": kw,
                         "n_zero": int((meds == 0).sum()),
                         "p_two_sided": float(sps.binomtest(kb, kb + kw, 0.5)
                                              .pvalue) if kb + kw else 1.0},
        "median_of_case_medians": float(np.median(meds))}
    h2h = (med_r.reindex(med_p.index) - med_p["PSO"])
    pb_["head_to_head_all_medians"] = {
        "reflect_lower": int((h2h < 0).sum()),
        "reflect_higher": int((h2h > 0).sum()),
        "equal": int((h2h == 0).sum())}
    fam_of = B.drop_duplicates("instance").set_index("instance").domain
    pb_["family_median_gap_to_bk_all_instances"] = {
        f: {"PSO": float(B[B.domain == f].gap_pso.median()),
            "PSO-reflect": float(B[B.domain == f].gap_reflect.median())}
        for f in fam_order}
    pb_["face_fraction_all_additional_note"] = (
        "clip columns from the verification sample (seeds in CLIP_SEEDS); "
        "reflect columns from all seeds; eval = mean fraction of coordinates "
        "on a face over all evaluated points; best = same for the argmin")
    pb_["face_fraction_all_additional"] = {
        f: {"clip_eval": float(B[B.domain == f].face_eval_frac_clip.mean()),
            "reflect_eval": float(B[B.domain == f].face_eval_frac_reflect.mean()),
            "clip_best": float(B[B.domain == f].frac_bound_clip.mean()),
            "reflect_best": float(B[B.domain == f].frac_bound_reflect.mean())}
        for f in fam_order}
    # exploratorio: Welch por optimizador en el campo con PSO-reflect
    pb_["welch_all_optimizers_exploratory"] = {
        ("PSO-reflect" if o == "PSO" else o): welch_with_ci(
            cluster_props(Wp2, o, clus_p).values,
            cluster_props(Wb, o, clus_b).values) for o in OPTS}
    out["part_a"] = pa
    out["part_b"] = pb_

    # ------------------------------------------------------------------
    # Lectura adicional (NO pre-declarada): contraste simetrico con BBOB
    # ------------------------------------------------------------------
    med_rb = C.groupby("instance").best_reflect.median()
    med_b2 = med_b.copy()
    med_b2["PSO"] = med_rb.reindex(med_b2.index)
    assert med_b2["PSO"].notna().all()
    Wb2 = frac_wins(med_b2)
    pb2 = cluster_props(Wb2, "PSO", clus_b)
    w3 = welch_with_ci(pp2.values, pb2.values)
    sp3 = studentized_permutation(pp2.values, pb2.values, n_perm=10_000,
                                  rng=np.random.default_rng(20260801))
    sh_p = np.array([Wp[o].mean() for o in OPTS])
    sh_b = np.array([Wb[o].mean() for o in OPTS])
    sh_p2 = np.array([Wp2[o].mean() for o in OPTS])
    sh_b2 = np.array([Wb2[o].mean() for o in OPTS])
    nr = np.array([o != "random" for o in OPTS])
    kt = lambda x, y: float(sps.kendalltau(x[nr], y[nr]).statistic)
    out["additional_not_predeclared"] = {
        "symmetric_contrast": {
            "description": "PSO-reflect on both sides: 19 process clusters vs "
                           "24 BBOB function clusters (BBOB PSO-reflect runs, "
                           "30 seeds, rows with domain=BBOB in "
                           "pso_reflect_30seeds.csv)",
            "bbob_share_pso_reflect": float(Wb2["PSO"].mean()),
            "bbob_share_pso_stored": float(Wb["PSO"].mean()),
            "win_shares_bbob_with_reflect": {
                ("PSO-reflect" if o == "PSO" else o): float(Wb2[o].mean())
                for o in OPTS},
            "process_cluster_mean": float(pp2.mean()),
            "bbob_cluster_mean": float(pb2.mean()),
            **w3, "stud_perm_descr": sp3},
        "kendall_tau_no_random_point": {
            "stored": kt(sh_p, sh_b),
            "reflect_process_only": kt(sh_p2, sh_b),
            "reflect_both_sides": kt(sh_p2, sh_b2)},
        "bbob_face_fraction": {
            "clip_eval": float(C.face_eval_frac_clip.mean()),
            "reflect_eval": float(C.face_eval_frac_reflect.mean()),
            "clip_best": float(C.frac_bound_clip.mean()),
            "reflect_best": float(C.frac_bound_reflect.mean())},
        "csv_rows": {"process": int(len(B)), "bbob": int(len(C))}}

    # ------------------------------------------------------------------
    # Veredicto pre-declarado
    # ------------------------------------------------------------------
    share = float(Wp2["PSO"].mean())
    c1, c2 = share > 0.20, w2["p"] < 0.05
    out["verdict"] = {
        "process_share_pso_reflect": share,
        "criterion_share_above_20pct": bool(c1),
        "confirmatory_welch_p": w2["p"],
        "criterion_p_below_0.05": bool(c2),
        "conclusion": ("boundary accumulation is judged not to drive the main "
                       "result" if (c1 and c2) else
                       "the PSO result depends on boundary handling")}
    OUT_JSON.write_text(json.dumps(_clean(out), indent=2), encoding="utf-8")
    print(json.dumps(_clean(out["verdict"]), indent=2))
    print(f"escrito {OUT_JSON.name} y {OUT_CSV.name}; {wall/60:.1f} min")


if __name__ == "__main__":
    main()
