"""Auditoria de alcanzabilidad: cada instancia de la suite admite un diseno limpio.

POR QUE EXISTE
--------------
Una variante cuya especificacion ningun diseno de la caja puede cumplir no sirve
para comparar optimizadores: su "optimo" es el punto que menos viola la
especificacion, y la comparacion mide otra cosa. Los filtros `sthe.attainable` y `column.attainable` son condiciones
necesarias; este script da la suficiente, con un diseno testigo por instancia.

CRITERIO (escrito antes de correr, 2026-11-13)
----------------------------------------------
PASS si y solo si cada una de las 164 instancias tiene al menos un punto de su
caja con status OK (objetivo calculado y todas las especificaciones cumplidas).
El testigo se guarda y se vuelve a evaluar antes de escribir.

PROCEDIMIENTO
-------------
1. Muestra Sobol de 4096 puntos (semilla 11). Si contiene puntos OK, el testigo
   es el de menor objetivo.
2. Si no contiene ninguno, evolucion diferencial de SciPy sobre el objetivo
   penalizado (semilla 3, poblacion 30 d, inicio Sobol, sin pulido), anotando
   el mejor punto OK visitado.
El testigo certifica que la especificacion es alcanzable. No es el optimo ni
entra a ninguna comparacion de optimizadores.

Salida: results/v3/attainability.json
Uso:    ~/.venvs/la1/bin/python run_attainability_audit.py            (~minutos)
        ~/.venvs/la1/bin/python run_attainability_audit.py --verify   (segundos:
            vuelve a evaluar los testigos guardados y falla si alguno no es OK)
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "v3" / "attainability.json"
FAMILIES = ("sthe", "hen", "column", "reactor", "flash", "batch")
N_SUITE = 164
N_SOBOL, SEED_SOBOL, SEED_DE = 4096, 11, 3


def _instance(fam: str, name: str):
    from run_v3_baselines import _family_map
    return _family_map(fam)[name]


def audit(args: tuple[str, str]) -> dict:
    from scipy.optimize import differential_evolution

    from la1.sampling import sobol_design

    fam, name = args
    inst = _instance(fam, name)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    X = sobol_design(inst.bounds, N_SOBOL, seed=SEED_SOBOL)
    res = [inst.fn(x) for x in X]
    st = np.array([int(s) for _, s in res])
    y = np.array([v if int(s) == 0 else np.inf for v, s in res], float)
    rec = {"instance": name, "family": fam, "d": int(inst.d),
           "sobol_clean": int((st == 0).sum()),
           "sobol_with_objective": int((st != 1).sum())}
    if rec["sobol_clean"] > 0:
        i = int(np.argmin(y))
        rec.update(method="sobol", witness=[float(v) for v in X[i]],
                   witness_objective=float(y[i]))
    else:
        best = {"y": np.inf, "x": None, "n": 0}

        def f(x):
            xc = np.clip(x, lo, hi)
            v, s = inst.fn(xc)
            if int(s) == 0:
                best["n"] += 1
                if v < best["y"]:
                    best["y"], best["x"] = float(v), xc.copy()
            return float(v) if np.isfinite(v) else 1e12

        r = differential_evolution(f, list(map(tuple, inst.bounds)), seed=SEED_DE,
                                   popsize=30, maxiter=max(60, 6000 // inst.d),
                                   tol=0, polish=False, init="sobol")
        rec.update(method="differential evolution", search_evaluations=int(r.nfev),
                   search_clean_points=int(best["n"]),
                   witness=None if best["x"] is None else [float(v) for v in best["x"]],
                   witness_objective=None if best["x"] is None else best["y"])
    if rec["witness"] is not None:
        v, s = inst.fn(np.asarray(rec["witness"], float))
        assert int(s) == 0 and float(v) == rec["witness_objective"], name
    return rec


def tasks() -> list[tuple[str, str]]:
    from run_v3_baselines import _family_map
    out = [(f, n) for f in FAMILIES for n in sorted(_family_map(f))]
    assert len(out) == N_SUITE, len(out)
    return out


def verify() -> None:
    d = json.loads(OUT.read_text(encoding="utf-8"))
    recs = {r["instance"]: r for r in d["instances"]}
    todo = tasks()
    assert set(recs) == {n for _, n in todo}, "el artefacto no cubre la suite vigente"
    bad = []
    for fam, name in todo:
        r = recs[name]
        v, s = _instance(fam, name).fn(np.asarray(r["witness"], float))
        if int(s) != 0 or float(v) != r["witness_objective"]:
            bad.append(name)
    print(f"testigos reevaluados: {len(todo) - len(bad)}/{len(todo)} limpios e identicos")
    if bad:
        raise SystemExit(f"ALCANZABILIDAD: FALLA en {bad}")


def main() -> None:
    if "--verify" in sys.argv:
        verify()
        return
    todo = tasks()
    with ProcessPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(audit, todo, chunksize=2))
    missing = [r["instance"] for r in out if r["witness"] is None]
    searched = [r for r in out if r["method"] != "sobol"]
    by_family = {}
    for r in out:
        b = by_family.setdefault(r["family"], {"n": 0, "with_witness": 0,
                                               "no_clean_point_in_sobol": 0})
        b["n"] += 1
        b["with_witness"] += r["witness"] is not None
        b["no_clean_point_in_sobol"] += r["method"] != "sobol"
    summary = {"n_instances": len(out), "n_with_witness": len(out) - len(missing),
               "n_no_clean_point_in_sobol": len(searched),
               "instances_no_clean_point_in_sobol": [r["instance"] for r in searched],
               "without_witness": missing, "by_family": by_family,
               "pass": not missing}
    OUT.write_text(json.dumps(
        {"date": "2026-11-13", "script": "run_attainability_audit.py",
         "criterion": "every instance has at least one point with status OK",
         "sobol_points": N_SOBOL, "sobol_seed": SEED_SOBOL, "de_seed": SEED_DE,
         "summary": summary, "instances": out}, indent=1), encoding="utf-8")
    print(f"instancias: {len(out)} | con testigo: {summary['n_with_witness']} | "
          f"sin punto limpio en {N_SOBOL} Sobol: {len(searched)}")
    for r in searched:
        print(f"  {r['instance']:20s} d={r['d']:2d}  puntos limpios en la busqueda: "
              f"{r['search_clean_points']}")
    if missing:
        raise SystemExit(f"ALCANZABILIDAD: FALLA, sin testigo en {missing}")
    print(f"PASS -> {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
