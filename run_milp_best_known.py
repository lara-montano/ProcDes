"""Cotejo MILP con los mejores diseños de caja negra de HEN (añadido el 2026-11-21).

MOTIVO
------
El cotejo de run_milp_crosscheck.py compara el MILP de Yee y Grossmann con el minimo de
4 096 diseños de Sobol. Ese minimo queda de 6 a 19 veces por encima del optimo, asi que la
cota no podia fallar salvo por un error grueso. Este script usa en su lugar el mejor diseño
conocido de cada caso base (results/v3/best_designs.json, el mejor de las 90 corridas de
PSO, CMA-ES y DE), que si esta optimizado, y reporta dos comparaciones:

1. Cota con potencia: servicios + costo fijo del mejor diseño (la cantidad que minimiza el
   MILP, con los mismos coeficientes) frente al optimo del MILP. Debe quedar por encima.
2. Costo anual total (TAC), el objetivo de la suite: el del mejor diseño frente al del
   diseño del MILP, cuya area se calcula despues de resolver (results/milp_optima.json).
   El MILP no optimiza el area, asi que esta comparacion no tiene cota: dice que tan bueno
   es cada diseño en el objetivo de la suite.

Los componentes del costo se recalculan con una copia de la cascada de
la1.portfolio.hen._evaluate y se comprueba que su suma reproduce el TAC del evaluador y que
el diseño no viola ninguna especificacion.

Salida: results/milp_best_known.json
Uso:    ~/.venvs/la1/bin/python run_milp_best_known.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from la1.portfolio.hen import DT_FLOOR, EPS_Q, _chen_lmtd, _evaluate, _import_cases

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def components(x: np.ndarray, case: dict) -> dict:
    """Copia de la cascada de _evaluate que separa costo fijo, area y servicios."""
    nH, nC, K = case["nH"], case["nC"], case["K"]
    hot, cold = case["hot_streams"], case["cold_streams"]
    util, costs = case["utilities"], case["costs"]
    U, DTmin = case["U"], case["DTmin"]
    Cf, Ca, beta = costs["Cf"], costs["Ca"], costs.get("beta", 1.0)
    FCp_h = np.array([s["FCp"] for s in hot], float)
    FCp_c = np.array([s["FCp"] for s in cold], float)
    Tin_h = np.array([s["Tin"] for s in hot], float)
    Tout_h = np.array([s["Tout"] for s in hot], float)
    Tin_c = np.array([s["Tin"] for s in cold], float)
    Tout_c = np.array([s["Tout"] for s in cold], float)
    rem_h = FCp_h * (Tin_h - Tout_h)
    rem_c = FCp_c * (Tout_c - Tin_c)
    Th, Tc = Tin_h.copy(), Tin_c.copy()
    fixed = area_cost = utility = violation = 0.0
    n_matches = n_utility = 0
    idx = 0
    for k in range(K):
        for i in range(nH):
            for j in range(nC):
                frac = float(x[idx]); idx += 1
                driving = Th[i] - Tc[j]
                if driving <= DT_FLOOR:
                    continue
                q_max = min(rem_h[i], rem_c[j], driving * min(FCp_h[i], FCp_c[j]))
                if q_max <= EPS_Q:
                    continue
                qk = frac * q_max
                if qk <= EPS_Q:
                    continue
                Th_out, Tc_out = Th[i] - qk / FCp_h[i], Tc[j] + qk / FCp_c[j]
                dt1, dt2 = max(Th[i] - Tc_out, DT_FLOOR), max(Th_out - Tc[j], DT_FLOOR)
                fixed += Cf
                area_cost += Ca * (qk / (U * _chen_lmtd(dt1, dt2))) ** beta
                violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin
                n_matches += 1
                Th[i], Tc[j] = Th_out, Tc_out
                rem_h[i] -= qk; rem_c[j] -= qk
    T_hu_in, T_hu_out = util["hot"]["Tin"], util["hot"]["Tout"]
    T_cu_in, T_cu_out = util["cold"]["Tin"], util["cold"]["Tout"]
    for i in range(nH):
        qcu = max(0.0, rem_h[i])
        if qcu <= EPS_Q:
            continue
        dt1, dt2 = max(Th[i] - T_cu_out, DT_FLOOR), max(Tout_h[i] - T_cu_in, DT_FLOOR)
        fixed += Cf
        area_cost += Ca * (qcu / (U * _chen_lmtd(dt1, dt2))) ** beta
        utility += costs["Ccu"] * qcu
        violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin
        n_utility += 1
    for j in range(nC):
        qhu = max(0.0, rem_c[j])
        if qhu <= EPS_Q:
            continue
        dt1, dt2 = max(T_hu_in - Tout_c[j], DT_FLOOR), max(T_hu_out - Tc[j], DT_FLOOR)
        fixed += Cf
        area_cost += Ca * (qhu / (U * _chen_lmtd(dt1, dt2))) ** beta
        utility += costs["Chu"] * qhu
        violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin
        n_utility += 1
    return {"fixed": fixed, "area": area_cost, "utility": utility,
            "tac": fixed + area_cost + utility, "violation": violation,
            "n_matches": n_matches, "n_utility_exchangers": n_utility}


def main() -> None:
    cs = _import_cases()
    milp = json.loads((R / "milp_optima.json").read_text())
    best = json.loads((R / "v3" / "best_designs.json").read_text())["cases"]
    out = {"fecha": "2026-11-21", "casos": {}}
    for name in ["2H2C", "3H3C", "5H5C"]:
        case = cs.get_case(name)
        rec = best[f"HEN_{name}"]
        x = np.asarray(rec["x"], float)
        comp = components(x, case)
        tac_eval, _ = _evaluate(x, case, lam=0.0)
        assert math.isclose(comp["tac"], tac_eval, rel_tol=1e-12), (name, comp["tac"], tac_eval)
        assert comp["violation"] == 0.0, (name, comp["violation"])
        assert math.isclose(comp["tac"], float(rec["best"]), rel_tol=1e-9), (name, comp["tac"], rec["best"])
        m = milp[name]
        uf = comp["utility"] + comp["fixed"]
        out["casos"][name] = {
            "encontrado_por": rec["found_by"], "semilla": int(rec["seed"]),
            "milp_obj": m["milp_obj"], "mejor_servicios_mas_fijo": uf,
            "razon_servicios_mas_fijo": uf / m["milp_obj"],
            "cota_se_cumple": bool(uf >= m["milp_obj"] - 1e-6),
            "tac_mejor": comp["tac"], "tac_diseno_milp": m["TAC"],
            "razon_tac": comp["tac"] / m["TAC"],
            "mejor_componentes": comp,
            "milp_componentes": {k: m[k] for k in ("fixed_cost", "utility_cost", "area_cost")},
        }
        c = out["casos"][name]
        print(f"{name}: servicios+fijo {uf:12,.0f} vs MILP {m['milp_obj']:10,.0f} "
              f"(x{c['razon_servicios_mas_fijo']:.2f}, cota {'se cumple' if c['cota_se_cumple'] else 'VIOLADA'}); "
              f"TAC {comp['tac']:12,.0f} vs diseño MILP {m['TAC']:12,.0f} (x{c['razon_tac']:.3f}); "
              f"unidades {comp['n_matches']}+{comp['n_utility_exchangers']}")
    (R / "milp_best_known.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("results/milp_best_known.json escrito")


if __name__ == "__main__":
    main()
