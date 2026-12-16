"""B2-features — ELA de las 810 instancias bbob-constrained (exploratorio).

Segunda via, independiente de las cuotas de victoria de B2, para el mismo
confound: ¿penalizar funciones sinteticas las acerca al dominio EN EL ESPACIO
DE FEATURES? B2 ya mostro que en desempeño las aleja (L1 0.91 -> 1.09); esto
mide si en geometria de paisaje pasa lo mismo.

PROTOCOLO: identico al de features del portafolio (reusa `features_of`):
Sobol 40d redondeado, 3 semillas 1000*rep+7, features sobre el objetivo
PENALIZADO (el espejo del status 3, igual que en las familias penalizadas de
proceso), todo punto viable por construccion.

LECTURAS PRE-DECLARADAS (exploratorio, §0.1.2; escritas antes de correr)
------------------------------------------------------------------------
En el espacio z conjunto (proceso + BBOB i1-i5 + restringidas), con las
features utilizables congeladas:
  (i)  Si las restringidas quedan MAS CERCA de la nube de proceso que las
       irrestrictas (distancia mediana menor y/o capturan una fraccion
       sustancial de vecinos mas cercanos de proceso) -> la penalizacion SI
       mueve el paisaje sintetico hacia el dominio aunque el desempeño diverja
       (B2) -> refuerza el negativo "las features baratas no llevan la señal
       del ganador".
  (ii) Si NO quedan mas cerca -> coherencia total con B2: la penalizacion no
       es lo que distingue al dominio, ni en desempeño ni en paisaje; la
       limitacion residual se encoge otra vez.
Ambas lecturas se reportan tal cual salgan.

Uso:
  ~/.venvs/la1/bin/python run_b2_features.py --smoke
  ~/.venvs/la1/bin/python run_b2_features.py          # corre y analiza al final
  ~/.venvs/la1/bin/python run_b2_features.py --analyze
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
OUT = V3 / "features_bbob_constrained.csv"
DIMS = (5, 10, 20)
IIDS = (1, 2, 3, 4, 5)
N_WORKERS = 8


def make_instance(fid: int, iid: int, d: int):
    from la1.instance import Status
    from la1.portfolio.live import LiveInstance
    from run_b2_constrained import make_penalized
    fn, bounds, _ = make_penalized(fid, iid, d)
    return LiveInstance(
        name=f"CONS_f{fid:02d}_i{iid}_d{d}", domain="BBOB-CONS",
        bounds=bounds, var_names=tuple(f"x{i+1}" for i in range(d)),
        var_types=("cont",) * d,
        source=f"bbob-constrained f{fid} i{iid} d{d}, penalizacion graduada 10x",
        fn=lambda x: (fn(x), Status.OK))


def compute_one(spec):
    fid, iid, d = spec
    from run_instance_space import features_of
    inst = make_instance(fid, iid, d)
    rows = features_of(inst)
    for r in rows:
        r["instance"] = inst.name
    return rows


def smoke():
    t0 = time.time()
    rows = compute_one((17, 1, 10))
    import math
    n_fin = sum(1 for k, v in rows[0].items()
                if isinstance(v, float) and math.isfinite(v))
    print(f"SMOKE: {len(rows)} reps, {n_fin} features finitas en rep 0, "
          f"{time.time()-t0:.1f}s -> estimado total ~"
          f"{(time.time()-t0)/3*810*3/60/N_WORKERS:.0f} min con {N_WORKERS} workers")


def analyze():
    usable = sorted(pd.read_csv(HERE / "results" / "features" /
                                "portfolio_usable.csv", index_col=0)
                    .query("usable").index)
    fe_proc = pd.read_csv(HERE / "results" / "instance_space_features.csv")
    fe_proc = fe_proc[fe_proc.domain != "BBOB"]
    fe_bbob = pd.read_csv(V3 / "features_bbob5.csv")
    fe_cons = pd.read_csv(OUT)
    both = pd.concat([fe_proc, fe_bbob, fe_cons], ignore_index=True)
    M = both.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    Z = (X[:, keep] - X[:, keep].mean(0)) / X[:, keep].std(0)
    dom = M.domain.to_numpy()
    P = Z[(dom != "BBOB") & (dom != "BBOB-CONS")]
    B = Z[dom == "BBOB"]
    C = Z[dom == "BBOB-CONS"]
    rng = np.random.default_rng(7)

    def medd(A, Bm, n=200_000):
        ia = rng.integers(0, len(A), n)
        ib = rng.integers(0, len(Bm), n)
        return float(np.median(np.linalg.norm(A[ia] - Bm[ib], axis=1)))

    d_pb, d_pc = medd(P, B), medd(P, C)
    # vecino sintetico mas cercano de cada instancia de proceso: ¿de que suite?
    nn_cons = 0
    dmin_b, dmin_c = [], []
    for z in P:
        db = float(np.linalg.norm(B - z, axis=1).min())
        dc = float(np.linalg.norm(C - z, axis=1).min())
        dmin_b.append(db)
        dmin_c.append(dc)
        nn_cons += dc < db
    out = {"date": "2026-08-01", "n_features_finite": int(keep.sum()),
           "n_process": int(len(P)), "n_bbob": int(len(B)),
           "n_constrained": int(len(C)),
           "median_dist_process_to_bbob": d_pb,
           "median_dist_process_to_constrained": d_pc,
           "nn_share_constrained": nn_cons / len(P),
           "median_nn_dist_bbob": float(np.median(dmin_b)),
           "median_nn_dist_constrained": float(np.median(dmin_c))}
    closer = d_pc < d_pb
    local = (nn_cons / len(P) < 0.5
             and out["median_nn_dist_constrained"] > out["median_nn_dist_bbob"])
    if closer and local:
        # Lectura sustantiva (piloto_resultados.md §42.4), generada desde los
        # valores para que el JSON guardado sea la salida del script.
        out["reading"] = (
            "MATIZADA tras ver ambos niveles: en geometria GRUESA las restringidas se "
            f"acercan a la nube de proceso (dist mediana {d_pb:.2f} -> {d_pc:.2f}), pero "
            f"en la estructura LOCAL no la capturan: solo {nn_cons / len(P):.0%} de las "
            "instancias de proceso tienen vecino sintetico restringido y la distancia NN "
            f"mediana es MAYOR ({out['median_nn_dist_constrained']:.2f} vs "
            f"{out['median_nn_dist_bbob']:.2f}). Combinado con B2-desempeño: la MISMA "
            "intervencion (penalizar) mueve las features HACIA el dominio y el perfil de "
            "victorias EN CONTRA. Es la version intervencional del negativo que HENYG dio "
            "de forma asociativa: las features baratas y el ganador se mueven de forma "
            "independiente.")
    else:
        out["reading"] = ("(i) las restringidas quedan MAS CERCA en features pese a "
                          "divergir en desempeño" if closer else
                          "(ii) las restringidas NO quedan mas cerca: coherente con "
                          "las cuotas de B2")
    (V3 / "b2_features_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"features finitas: {keep.sum()}/{len(usable)}")
    print(f"dist mediana proceso->BBOB irrestricta : {d_pb:.2f}")
    print(f"dist mediana proceso->BBOB restringida : {d_pc:.2f}")
    print(f"vecino sintetico mas cercano restringido: {nn_cons}/{len(P)} "
          f"({nn_cons/len(P):.0%})")
    print(f"dist NN mediana: irrestricta {out['median_nn_dist_bbob']:.2f}, "
          f"restringida {out['median_nn_dist_constrained']:.2f}")
    print(f"\nLECTURA: {out['reading']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    if args.analyze:
        return analyze()

    specs = [(f, i, d) for f in range(1, 55) for i in IIDS for d in DIMS]
    done = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        done = set(pd.read_csv(OUT).instance.unique())
    specs = [s for s in specs
             if f"CONS_f{s[0]:02d}_i{s[1]}_d{s[2]}" not in done]
    specs.sort(key=lambda s: -s[2])
    print(f"instancias pendientes: {len(specs)} (saltadas {len(done)})", flush=True)

    cols = list(pd.read_csv(V3 / "features_bbob5.csv", nrows=0).columns)
    new = not (OUT.exists() and OUT.stat().st_size > 0)
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        t0, nd = time.time(), 0
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = {ex.submit(compute_one, s): s for s in specs}
            for fut in as_completed(futs):
                for r in fut.result():
                    w.writerow(r)
                fh.flush()
                nd += 1
                if nd % 50 == 0 or nd == len(specs):
                    el = time.time() - t0
                    print(f"  {nd}/{len(specs)}  {el/60:.1f} min  "
                          f"ETA {el/nd*(len(specs)-nd)/60:.0f} min", flush=True)
    print("COMPLETO", flush=True)
    analyze()


if __name__ == "__main__":
    main()
