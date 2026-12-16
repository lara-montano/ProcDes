"""Acierto del ganador de la instancia BBOB mas cercana (exploratorio).

MOTIVO
------
El manuscrito pregunta si las features del paisaje explican que optimizador gana en una
instancia de proceso. Este script lo mide de forma directa: elige el optimizador que gana
en la instancia BBOB mas cercana (o en las cinco mas cercanas) y lo compara con el ganador
de la instancia de proceso. La referencia es elegir siempre CMA-ES, el optimizador con mas
victorias en BBOB.

CRITERIO
--------
Ninguno: es descriptivo y se calculo con los resultados ya conocidos. No vuelve a correr
optimizadores.

DEFINICIONES
------------
Distancia: euclidiana en el espacio de las 21 features estandarizadas, con la misma matriz
y la misma estandarizacion que el mapeo familia -> funcion (run_b3_gate.py): 164 instancias
de proceso, tres controles HENYG y 1,080 instancias BBOB. Los controles entran en la
estandarizacion, como en el mapeo, y no en el acierto.
Voto de k vecinos: credito de victoria medio (regla de empates del articulo) de cada
optimizador en las k instancias BBOB mas cercanas; se elige el mayor. Si varios empatan, el
acierto se reparte entre ellos.
Acierto: credito de victoria del optimizador elegido en la instancia de proceso, promediado
sobre las 164. Referencia: credito de CMA-ES en las mismas instancias.
Intervalo: percentil 95 % de la diferencia (vecino menos referencia) al remuestrear los 19
casos base completos (B = 2000, numpy default_rng(20260801)).
Configuraciones: la principal y la de los dos cambios en ambas suites ("joint_both" de
run_sensitivity_extras.py).

Salida: results/v3/nearest_winner.json
Uso:    ~/.venvs/la1/bin/python run_nearest_winner.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_b3_gate as b3
import run_sensitivity_extras as rse  # carga las corridas guardadas; no corre su main()

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = rse.OPTS
KS = (1, 5)
B = 2000
SEED = 20260801


def neighbor_order() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    M, usable = b3.load_matrix("expanded")
    X = M[usable].to_numpy(float)
    X = X[:, np.isfinite(X).all(axis=0)]
    assert X.shape[1] == 21
    Z = (X - X.mean(0)) / X.std(0)
    isb = M.domain.eq("BBOB").to_numpy()
    names = M.instance.to_numpy()
    bidx = np.where(isb)[0]
    order = {}
    for i in np.where(~isb)[0]:
        d = np.linalg.norm(Z[i] - Z[bidx], axis=1)
        order[names[i]] = names[bidx[np.argsort(d, kind="stable")[:max(KS)]]]
    # el primer vecino coincide con el del mapeo publicado
    nn, _, _, _ = b3.nn_functions(M, usable)
    assert all(order[n][0].split("_")[1] == f for n, f in nn.items())
    return names, bidx, order


def main() -> None:
    _, _, order = neighbor_order()
    out = {"script": "run_nearest_winner.py",
           "role": "exploratorio; sin criterio", "ks": list(KS), "B": B, "seed": SEED,
           "configurations": {}}
    for conf in ("stored", "joint_both"):
        df_p, df_b = rse.READINGS[conf][0], rse.READINGS[conf][1]
        Wp = rse.frac_wins(rse.medians(df_p))[OPTS]
        Wb = rse.frac_wins(rse.medians(df_b))[OPTS]
        assert len(Wp) == 164 and len(Wb) == 1080
        base = Wp.index.str.split("_v").str[0].to_numpy()
        ref = Wp["CMA-ES"].to_numpy()
        assert Wb.mean().idxmax() == "CMA-ES"
        cases = sorted(set(base))
        members = {c: np.where(base == c)[0] for c in cases}
        assert len(cases) == 19
        res = {"always_CMA-ES": {"hits": float(ref.sum()), "share": float(ref.mean())}}
        for k in KS:
            hit = np.empty(len(Wp))
            for j, name in enumerate(Wp.index):
                c = Wb.loc[order[name][:k]].mean().to_numpy()
                tied = np.isclose(c, c.max(), rtol=0.0, atol=1e-12)
                hit[j] = Wp.iloc[j].to_numpy()[tied].mean()
            rng = np.random.default_rng(SEED)          # RNG fresco por fila
            dif = hit - ref
            boots = np.empty(B)
            for b in range(B):
                idx = np.concatenate([members[cases[c]] for c in rng.integers(0, 19, 19)])
                boots[b] = dif[idx].mean()
            by_case = pd.Series(dif).groupby(base).mean()
            res[f"k={k}"] = {"hits": float(hit.sum()), "share": float(hit.mean()),
                             "difference": float(dif.mean()),
                             "ci95": [float(np.quantile(boots, q)) for q in (0.025, 0.975)],
                             "base_cases_above": int((by_case > 1e-12).sum()),
                             "base_cases_below": int((by_case < -1e-12).sum())}
        out["configurations"][conf] = res
    (V3 / "nearest_winner.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for conf, r in out["configurations"].items():
        for k, v in r.items():
            print(conf, k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
