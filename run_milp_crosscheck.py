"""Etapa B del cross-check: cota MILP en los tres casos HEN.

Para cada caso, muestrea la codificacion B (factible por reparacion) y calcula en
cada punto la MISMA cantidad que minimiza el MILP de X1: servicios + costo fijo,
con los mismos coeficientes del mismo dict de caso. La cota que debe cumplirse:

    min muestreado (servicios+fijo) >= optimo del MILP

Si fallara, la codificacion estaria produciendo disenos fuera de la
superestructura del MILP (o una de las dos implementaciones estaria mal).

Uso:  PYTHONHASHSEED=12345 ~/.venvs/la1/bin/python run_milp_crosscheck.py
"""
import json

import numpy as np

from la1.portfolio.hen import (EPS_Q, REPAIR_ITERS, _import_cases,
                               _yg_cascade, _yg_min_approach, _yg_raw_loads)
from la1.sampling import sobol_design

N_SAMPLE = 4096
cs = _import_cases()
milp = json.loads(open("results/milp_optima.json").read())
out = {}

for name in ["2H2C", "3H3C", "5H5C"]:
    case = cs.get_case(name)
    nH, nC, K = case["nH"], case["nC"], case["K"]
    DTmin = case["DTmin"]
    costs = case["costs"]
    Cf, Chu, Ccu = costs["Cf"], costs["Chu"], costs["Ccu"]
    FCp_h = np.array([s["FCp"] for s in case["hot_streams"]], float)
    FCp_c = np.array([s["FCp"] for s in case["cold_streams"]], float)
    Tout_h = np.array([s["Tout"] for s in case["hot_streams"]], float)
    Tout_c = np.array([s["Tout"] for s in case["cold_streams"]], float)
    d = nH * nC * K
    bounds = np.column_stack([np.zeros(d), np.ones(d)])

    best, n_ok = np.inf, 0
    for x in sobol_design(bounds, N_SAMPLE, seed=7):
        q0 = _yg_raw_loads(x, case)
        if _yg_min_approach(q0, case) >= DTmin:
            alpha = 1.0
        elif _yg_min_approach(np.zeros_like(q0), case) < DTmin:
            continue                      # caso entero infactible: no deberia pasar
        else:
            lo, hi = 0.0, 1.0
            for _ in range(REPAIR_ITERS):
                mid = 0.5 * (lo + hi)
                if _yg_min_approach(q0 * mid, case) >= DTmin:
                    lo = mid
                else:
                    hi = mid
            alpha = lo
        q = q0 * alpha
        th, tc = _yg_cascade(q, case)
        qcu = FCp_h * (th[:, K] - Tout_h)
        qhu = FCp_c * (Tout_c - tc[:, 0])
        utility = Chu * qhu[qhu > EPS_Q].sum() + Ccu * qcu[qcu > EPS_Q].sum()
        fixed = Cf * (int((q > EPS_Q).sum())
                      + int((qhu > EPS_Q).sum()) + int((qcu > EPS_Q).sum()))
        val = utility + fixed
        n_ok += 1
        if val < best:
            best = val

    opt = milp[name]["milp_obj"]
    ok = best >= opt - 1e-6
    margin = best / opt
    out[name] = {"milp_obj": opt, "sampled_min": float(best),
                 "n_feasible": n_ok, "n_sample": N_SAMPLE,
                 "bound_holds": bool(ok), "ratio": float(margin)}
    print(f"{name}: MILP={opt:12,.0f}   min muestreado={best:12,.0f}   "
          f"factibles={n_ok}/{N_SAMPLE}   cota {'CUMPLE' if ok else 'VIOLADA'} "
          f"(x{margin:.1f})")

json.dump(out, open("results/milp_crosscheck.json", "w"), indent=2)
print("results/milp_crosscheck.json escrito")
