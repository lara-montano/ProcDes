"""Estadisticas del instance space con el conjunto BBOB de v3 (1,080 instancias).

POR QUE EXISTE ESTE SCRIPT
--------------------------
`run_instance_space.py` calculo la separacion contra las 216 instancias BBOB de
la primera version (una por funcion y dimension) y dejo
`results/instance_space_summary.json`. En v3 el conjunto sintetico paso a 1,080
instancias (5 transformaciones por funcion) y el manuscrito reporta las cifras
de ese conjunto mayor, pero nadie regenero el JSON. La auditoria de numeros del
2026-08-03 encontro la inconsistencia: el artefacto decia 162/168 y el
manuscrito 160/168. El manuscrito estaba en lo correcto; le faltaba respaldo
almacenado.

Este script recomputa esas estadisticas desde las features ya congeladas, sin
volver a muestrear nada, y escribe `results/v3/instance_space_v3.json`. El
protocolo es el de `run_instance_space.py`: promedio sobre replicas,
estandarizacion sobre todas las instancias, distancias en el espacio completo de
features (no en la proyeccion 2D).

El JSON viejo NO se sobrescribe: documenta la proyeccion de 216 que la figura
sigue mostrando, como declara su caption.

Uso:  ~/.venvs/la1/bin/python run_instance_space_v3.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "results"
PROC_DOMAINS = ["STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH"]


def main() -> None:
    usable = sorted(pd.read_csv(R / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    proc_rows = pd.read_csv(R / "instance_space_features.csv")
    proc_rows = proc_rows[~proc_rows.domain.eq("BBOB")]
    bbob_rows = pd.read_csv(R / "v3" / "features_bbob5.csv")

    df = pd.concat([proc_rows, bbob_rows], ignore_index=True)
    M = df.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    X, cols = X[:, keep], [c for c, k in zip(usable, keep) if k]
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)

    is_proc = M.domain.isin(PROC_DOMAINS).to_numpy()
    proc, synth = Z[is_proc], Z[~is_proc]

    def med(A, B) -> float:
        return float(np.median([np.linalg.norm(a - b) for a in A for b in B]))

    within_p, within_s, between = med(proc, proc), med(synth, synth), med(proc, synth)

    names = M.instance[is_proc].to_numpy()
    base = np.array([n.split("_v")[0] for n in names])
    nn_same = nn_same_base = nn_proc_same_base = 0
    for i, z in enumerate(proc):
        dist = np.array([np.linalg.norm(z - o) if j != i else np.inf
                         for j, o in enumerate(proc)])
        j_nn = int(np.argmin(dist))
        dp = float(dist[j_nn])
        ds = min(np.linalg.norm(z - o) for o in synth)
        nn_same += dp < ds
        # anadido el 2026-11-14: el vecino de proceso mas cercano, ¿sale del mismo caso base?
        nn_proc_same_base += base[j_nn] == base[i]
        nn_same_base += (dp < ds) and (base[j_nn] == base[i])

    out = {
        "fecha": "2026-08-03",
        "script": "run_instance_space_v3.py",
        "n_process": int(is_proc.sum()),
        "n_bbob": int((~is_proc).sum()),
        "n_features": len(cols),
        "median_within_process": within_p,
        "median_within_bbob": within_s,
        "median_between": between,
        "ratio_between_within": between / within_p,
        "nn_process_is_process": int(nn_same),
        "nn_process_is_process_same_base_case": int(nn_same_base),
        "nearest_process_neighbor_same_base_case": int(nn_proc_same_base),
        "frac_process_nn_is_process": nn_same / len(proc),
        "nota": ("sustituye a results/instance_space_summary.json para las cifras "
                 "del texto; aquel se conserva y describe la proyeccion de 216 "
                 "instancias que muestra la figura"),
    }
    (R / "v3" / "instance_space_v3.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    print(f"  instancias: {out['n_process']} proceso, {out['n_bbob']} BBOB, "
          f"{out['n_features']} features")
    print(f"  razon entre/dentro : {out['ratio_between_within']:.2f}")
    print(f"  vecino propio      : {nn_same}/{out['n_process']}")
    print("  -> results/v3/instance_space_v3.json")


if __name__ == "__main__":
    main()
