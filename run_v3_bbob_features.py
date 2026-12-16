"""B3 — Features ELA para las 1080 instancias BBOB (i1-i5, 9 dims).

Mismo protocolo que la corrida congelada, garantizado por REUSAR `features_of`
de run_instance_space.py (Sobol 40*d redondeado, 3 semillas 1000*rep+7, solo
puntos viables, `cheap_features` sobre X normalizada). Salida a
`results/v3/features_bbob5.csv` con el mismo esquema que
`results/instance_space_features.csv`, con la instancia nombrada
BBOB_fXX_iY_dZZ.

Insumo del gate de B3 (plan_v3 §B3): el mapeo familia -> funcion se sostiene si
la concentracion top-2 por familia no cae mas de 15 puntos con el vecindario
sintetico expandido. Ese analisis corre aparte, cuando este CSV este completo.

Reanudable: salta instancias ya presentes en el CSV de salida.

Uso:  ~/.venvs/la1/bin/python run_v3_bbob_features.py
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

import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT = V3 / "features_bbob5.csv"
BBOB_DIMS = (4, 5, 6, 8, 10, 12, 20, 27, 75)
BBOB_IIDS = (1, 2, 3, 4, 5)
N_WORKERS = 2          # los baselines v3 ocupan 6 de los 8 nucleos


def compute_one(spec: tuple[int, int, int]) -> list[dict]:
    fid, iid, d = spec
    from la1.portfolio.bbob import load_bbob
    from run_instance_space import features_of
    inst = load_bbob(fid, d, iid)
    rows = features_of(inst)
    name = f"BBOB_f{fid:02d}_i{iid}_d{d}"
    for r in rows:
        r["instance"] = name
    return rows


def main() -> None:
    V3.mkdir(parents=True, exist_ok=True)
    specs = [(fid, iid, d) for fid in range(1, 25)
             for iid in BBOB_IIDS for d in BBOB_DIMS]
    done: set[str] = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT)["instance"].unique())
    specs = [s for s in specs
             if f"BBOB_f{s[0]:02d}_i{s[1]}_d{s[2]}" not in done]
    specs.sort(key=lambda s: -s[2])       # d grande primero
    print(f"instancias pendientes: {len(specs)} (saltadas {len(done)})",
          flush=True)

    # columnas: las del CSV congelado, para que el merge sea trivial
    frozen_cols = list(pd.read_csv(HERE / "results" / "instance_space_features.csv",
                                   nrows=0).columns)
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=frozen_cols, extrasaction="ignore",
                           restval="")
        if new_file:
            w.writeheader()
        t0, ndone = time.time(), 0
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = {ex.submit(compute_one, s): s for s in specs}
            for fut in as_completed(futs):
                for r in fut.result():
                    w.writerow(r)
                fh.flush()
                ndone += 1
                if ndone % 25 == 0 or ndone == len(specs):
                    el = time.time() - t0
                    eta = el / ndone * (len(specs) - ndone)
                    print(f"  {ndone}/{len(specs)}  {el/60:.1f} min  "
                          f"ETA {eta/60:.0f} min", flush=True)
    print("COMPLETO", flush=True)


if __name__ == "__main__":
    main()
