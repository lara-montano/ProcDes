"""A4 + B3 — Re-run de baselines: 30 semillas y BBOB con instancias i1-i5.

Plan_v3 §A4/§B3, reglas transversales §0.1:
- Salida SOLO en `results/v3/` (§0.1.1); los CSV congelados no se tocan.
- Semillas 0..29 (§0.1.3). Las semillas 0..9 coinciden con la corrida
  congelada porque cada corrida es determinista por semilla: sirven de test de
  regresion, verificado en el modo --smoke antes del lanzamiento.
- BBOB: 24 funciones x 9 dims x instancias-transformacion 1..5 = 1080
  sintenticas (Long et al. 2022 motivan el paso de 1 a 5 instancias). Nombre:
  BBOB_fXX_iY_dZZ. La i1 es exactamente la funcion de la corrida congelada.
- Portafolio de proceso: los mismos 168 (19 casos base + variantes v00..v07
  con filtro de degeneracion determinista) + los 3 controles HENYG.
- Paralelo por procesos con cache de familia por worker; reanudable: al
  arrancar lee el CSV de salida y salta (instancia, optimizador) completos.

Uso:
  ~/.venvs/la1/bin/python run_v3_baselines.py --smoke   # regresion vs congelado
  ~/.venvs/la1/bin/python run_v3_baselines.py           # corrida completa
"""
from __future__ import annotations

# CRITICO (incidente 2026-07-31): fijar UN hilo BLAS por proceso ANTES de
# importar numpy. Sin esto, N workers x 8 hilos OpenBLAS = sobre-suscripcion
# y eigh(75x75) — el corazon de CMA-ES — pasa de ~1 ms a ~2.7 s (x2000).
# La corrida congelada era secuencial y nunca lo vio. Con spawn, este modulo
# se re-importa en cada worker, asi que el env llega antes que numpy tambien alli.
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
FROZEN = HERE / "results"
N_SEEDS = 30
N_WORKERS = 8  # 6->8 al terminar features (2026-07-31)
BBOB_DIMS = (4, 5, 6, 8, 10, 12, 20, 27, 75)
BBOB_IIDS = (1, 2, 3, 4, 5)
OUT_PROC = V3 / "baselines_process_30seeds.csv"
OUT_BBOB = V3 / "baselines_bbob5_30seeds.csv"
COLS = ("instance", "domain", "d", "budget", "optimizer", "seed", "best")

_family_cache: dict[str, dict] = {}


def _family_map(fam: str) -> dict:
    """name -> instancia; se construye una vez por worker y por familia."""
    if fam in _family_cache:
        return _family_cache[fam]
    from la1.portfolio import batch, column, flash, hen, reactor, sthe
    mods = {"sthe": sthe, "hen": hen, "column": column,
            "reactor": reactor, "flash": flash, "batch": batch}
    if fam == "henyg":
        insts = mods["hen"].load_all_yg()
    else:
        mod = mods[fam]
        insts = mod.load_all()
        keep, _ = mod.load_variants(8)
        insts += keep
    _family_cache[fam] = {i.name: i for i in insts}
    return _family_cache[fam]


def run_task(task: dict) -> tuple[dict, list[tuple]]:
    import run_baselines as rb
    if task["kind"] == "bbob":
        from la1.portfolio.bbob import load_bbob
        inst = load_bbob(task["fid"], task["d"], task["iid"])
    else:
        inst = _family_map(task["family"])[task["lookup"]]
    b = rb.budget_for(inst.d)
    fn = rb.OPTIMIZERS[task["optimizer"]]
    rows = []
    for seed in task["seeds"]:
        best = fn(inst, b, seed)
        rows.append((task["name"], inst.domain, inst.d, b,
                     task["optimizer"], seed, float(best)))
    return task, rows


def enumerate_tasks(seeds: list[int]) -> tuple[list[dict], list[dict]]:
    """(tareas_proceso+henyg, tareas_bbob); valida nombres contra lo congelado."""
    import run_baselines as rb
    opts = list(rb.OPTIMIZERS)

    proc_names: list[tuple[str, str]] = []          # (family, name)
    for fam in ("sthe", "hen", "column", "reactor", "flash", "batch"):
        proc_names += [(fam, n) for n in _family_map(fam)]
    frozen_names = set(pd.read_csv(FROZEN / "baselines.csv")["instance"].unique())
    got = {n for _, n in proc_names}
    assert got == frozen_names, (
        f"portafolio no reproduce el congelado: faltan {frozen_names - got}, "
        f"sobran {got - frozen_names}")
    henyg = [("henyg", n) for n in _family_map("henyg")]
    frozen_yg = set(pd.read_csv(FROZEN / "henyg_baselines.csv")["instance"].unique())
    assert {n for _, n in henyg} == frozen_yg, "HENYG no reproduce el congelado"

    t_proc = [{"kind": "process", "family": fam, "lookup": n, "name": n,
               "optimizer": o, "seeds": seeds}
              for fam, n in proc_names + henyg for o in opts]
    t_bbob = [{"kind": "bbob", "fid": fid, "iid": iid, "d": d,
               "name": f"BBOB_f{fid:02d}_i{iid}_d{d}", "optimizer": o,
               "seeds": seeds}
              for fid in range(1, 25) for iid in BBOB_IIDS for d in BBOB_DIMS
              for o in opts]
    return t_proc, t_bbob


def _load_done(path: Path) -> set[tuple[str, str]]:
    # st_size == 0: un kill anterior pudo dejar el archivo creado sin header
    # (el primer flush ocurre al completarse la primera tarea).
    if not path.exists() or path.stat().st_size == 0:
        return set()
    df = pd.read_csv(path)
    counts = df.groupby(["instance", "optimizer"])["seed"].nunique()
    return set(counts[counts >= N_SEEDS].index)


def smoke() -> None:
    """Regresion contra lo congelado antes de gastar un dia de maquina."""
    frozen = pd.read_csv(FROZEN / "baselines.csv")
    fb = pd.read_csv(FROZEN / "baselines_bbob.csv")
    checks = [
        ("process", "sthe", "STHE_CASE1", "PSO"),
        ("process", "hen", "HEN_2H2C", "DE"),
        ("process", "column", "COL_HARD_v03", "CMA-ES"),
        ("bbob", None, "BBOB_f16_i1_d12", "PSO"),
    ]
    print("SMOKE: recomputo semillas 0-1 y comparo con lo congelado")
    worst = 0.0
    for kind, fam, name, opt in checks:
        task = ({"kind": "bbob", "fid": 16, "iid": 1, "d": 12,
                 "name": name, "optimizer": opt, "seeds": [0, 1]}
                if kind == "bbob" else
                {"kind": "process", "family": fam, "lookup": name,
                 "name": name, "optimizer": opt, "seeds": [0, 1]})
        _, rows = run_task(task)
        ref_name = name.replace("_i1_", "_") if kind == "bbob" else name
        src = fb if kind == "bbob" else frozen
        for (_, _, _, _, o, seed, best) in rows:
            ref = src[(src.instance == ref_name) & (src.optimizer == o) &
                      (src.seed == seed)]["best"]
            assert len(ref) == 1, f"sin referencia congelada para {ref_name}/{o}/{seed}"
            diff = abs(best - float(ref.iloc[0]))
            rel = diff / max(abs(float(ref.iloc[0])), 1e-12)
            worst = max(worst, rel)
            status = "OK " if rel < 1e-9 else "DIFF"
            print(f"  [{status}] {name:20s} {o:10s} seed={seed}  "
                  f"v3={best:.6g}  congelado={float(ref.iloc[0]):.6g}  rel={rel:.2e}")
    print(f"SMOKE: peor diferencia relativa = {worst:.2e} "
          f"({'PASS' if worst < 1e-9 else 'FAIL'})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    V3.mkdir(parents=True, exist_ok=True)
    seeds = list(range(N_SEEDS))
    t_proc, t_bbob = enumerate_tasks(seeds)
    done_p, done_b = _load_done(OUT_PROC), _load_done(OUT_BBOB)
    t_proc = [t for t in t_proc if (t["name"], t["optimizer"]) not in done_p]
    t_bbob = [t for t in t_bbob if (t["name"], t["optimizer"]) not in done_b]
    tasks = sorted(t_proc + t_bbob, key=lambda t: -t.get("d", 12) if t["kind"] == "bbob"
                   else -_family_cache[t["family"]][t["lookup"]].d)
    print(f"tareas pendientes: proceso+henyg {len(t_proc)}, bbob {len(t_bbob)} "
          f"(saltadas: {len(done_p)}+{len(done_b)})", flush=True)

    files = {}
    writers = {}
    for path, key in ((OUT_PROC, "process"), (OUT_BBOB, "bbob")):
        new = not path.exists()
        files[key] = open(path, "a", newline="")
        writers[key] = csv.writer(files[key])
        if new:
            writers[key].writerow(COLS)

    t0, ndone = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for fut in as_completed(futs):
            task, rows = fut.result()
            key = "bbob" if task["kind"] == "bbob" else "process"
            writers[key].writerows(rows)
            files[key].flush()
            ndone += 1
            if ndone % 50 == 0 or ndone == len(tasks):
                el = time.time() - t0
                eta = el / ndone * (len(tasks) - ndone)
                print(f"  {ndone}/{len(tasks)} tareas  {el/60:.1f} min  "
                      f"ETA {eta/3600:.1f} h", flush=True)
    for f in files.values():
        f.close()
    print("COMPLETO", flush=True)


if __name__ == "__main__":
    main()
