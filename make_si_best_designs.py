"""Tabla del SI: el mejor diseno conocido de cada caso base y su lectura fisica.

MOTIVO
------
Los mejores valores no bastan: sin el diseno no se ve
que especificaciones quedan activas ni que variables terminan en una cota de la
caja, que es justo lo que decide como se comporta cada optimizador.

QUE HACE
--------
Para cada uno de los 19 casos base toma el mejor punto de las 90 corridas
registradas de PSO, CMA-ES y DE (30 semillas cada uno, presupuesto estandar;
`results/v3/pso_boundary_runs_a.csv.gz`, la misma definicion de "best known"
de la tabla de frontera del SI: menor valor; ante empate exacto, orden PSO,
CMA-ES, DE y semilla ascendente). No corre ningun optimizador: vuelve a evaluar
el modelo en ese punto para leer sus magnitudes fisicas.

Por familia:
  COLUMN   R/Rmin, recuperacion del ligero, q, etapas reales; pureza y
           recuperacion activas (a menos de 1e-3 relativo de su objetivo).
  REACTOR  temperatura y conversion acumulada por reactor; volumenes en la cota
           inferior; reactores en el techo de temperatura; refrigerantes en la
           cota superior; amortiguamiento de cada reactor (tasa de decaimiento
           del modo mas lento en unidades de q/V) y si esta en su minimo; si
           alguna chaqueta calienta (Tc > T).
  FLASH    presion por etapa, etapas con vapor, recuperacion.
  HEN      unidades con cargo fijo en el mejor punto frente a matches posibles;
           coordenadas exactamente en 0 y en 1.
  STHE     estado de la evaluacion (limpio, bandera o especificacion violada).
  BATCH    intervalos calentados sobre la temperatura de referencia; rendimiento
           frente a su objetivo.

Salidas: results/v3/best_designs.json y manuscrito/SI/tables/best_designs.tex
Uso:     ~/.venvs/la1/bin/python make_si_best_designs.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT_JSON = V3 / "best_designs.json"
OUT_TEX = HERE / "manuscrito" / "SI" / "tables" / "best_designs.tex"
ORDER = {"PSO": 0, "CMA-ES": 1, "DE": 2}
TOL_NEAR = 1e-3          # fraccion del ancho de la caja
TOL_ACTIVE = 1e-3        # holgura relativa de una especificacion activa
STATUS = {0: "clean", 1: "no objective", 2: "flagged", 3: "specification violated"}


def nat(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def best_points() -> pd.DataFrame:
    df = pd.read_csv(V3 / "pso_boundary_runs_a.csv.gz", float_precision="round_trip")
    df["x"] = df["x"].map(json.loads)
    df["o"] = df.optimizer.map(ORDER)
    df = df.sort_values(["instance", "best", "o", "seed"])
    return df.groupby("instance", sort=False).head(1).set_index("instance")


def _instances() -> dict:
    from la1.portfolio import batch, column, flash, hen, reactor, sthe
    out = {}
    for mod in (sthe, hen, column, reactor, flash, batch):
        for i in mod.load_all():
            out[i.name] = i
    return out


def read_column(name, x) -> dict:
    from la1.portfolio import column as C
    case = C.CASES[name[4:]]
    R, xD, xB, q = x
    D = case["F"] * (case["zF"] - xB) / (xD - xB)
    th = C._underwood_theta(case["alpha"], case["zF"], q)
    Rmin = case["alpha"] * xD / (case["alpha"] - th) + (1 - xD) / (1 - th) - 1.0
    rec = D * xD / (case["F"] * case["zF"])
    V = (R + 1.0) * D
    _, violation = C._design(np.asarray(x, float), case)
    return {"R_over_Rmin": R / Rmin, "xD": xD, "xB": xB, "q": q, "recovery": rec,
            "violation": float(violation),
            "purity_target": case["purity"], "recovery_target": case["recovery"],
            "purity_active": abs(xD - case["purity"]) <= TOL_ACTIVE * case["purity"],
            "recovery_active": abs(rec - case["recovery"]) <= TOL_ACTIVE * case["recovery"],
            "stripping_over_rectifying_vapor": (V - (1.0 - q) * case["F"]) / V}


def read_reactor(name, x) -> dict:
    from la1.portfolio import reactor as Rm
    p = Rm.base_params(name[len("CSTR_"):])
    cA, T = p["cA_in"], p["T_in"]
    rows = []
    for i in range(len(x) // 2):
        V, Tc = x[2 * i], x[2 * i + 1]
        n_states = len(Rm.steady_states(V, Tc, cA, T, p))
        cA, T = Rm._solve_reactor(V, Tc, cA, T, p)
        rows.append({"V": V, "Tc": Tc, "T": T, "conversion": 1.0 - cA / p["cA_in"],
                     "n_steady_states": n_states,
                     "decay_over_flush": Rm.decay_over_flush(V, T, cA, p),
                     "jacket_heats": bool(Tc > T)})
    conv = rows[-1]["conversion"]
    lo_v, hi_v = Rm.BOUNDS_V
    lo_t, hi_t = Rm.BOUNDS_TC
    eps_min = Rm.DAMPING_MIN
    return {"reactors": rows, "conversion": conv, "conversion_target": p["conv_target"],
            "conversion_active": abs(conv - p["conv_target"]) <= TOL_ACTIVE * p["conv_target"],
            "unconverted_over_target": (1.0 - conv) / (1.0 - p["conv_target"]),
            "temperature_limit": Rm.T_LIMIT,
            "n_at_temperature_limit": int(sum(abs(r["T"] - Rm.T_LIMIT) <= TOL_ACTIVE * Rm.T_LIMIT
                                              for r in rows)),
            "damping_min": eps_min,
            "min_decay_over_flush": min(r["decay_over_flush"] for r in rows),
            "n_at_damping_min": int(sum(abs(r["decay_over_flush"] - eps_min) <= TOL_ACTIVE * eps_min
                                        for r in rows)),
            "n_volumes_at_lower_bound": int(sum(r["V"] <= lo_v + TOL_NEAR * (hi_v - lo_v)
                                                for r in rows)),
            "n_coolants_at_upper_bound": int(sum(r["Tc"] >= hi_t - TOL_NEAR * (hi_t - lo_t)
                                                 for r in rows)),
            "largest_volume": max(r["V"] for r in rows),
            "n_reactors": len(rows),
            "all_unique_and_stable": all(r["n_steady_states"] == 1 for r in rows),
            "n_jackets_heating": int(sum(r["jacket_heats"] for r in rows)),
            "T_min": min(r["T"] for r in rows), "T_max": max(r["T"] for r in rows)}


def read_flash(name, x) -> dict:
    from la1.portfolio import flash as F
    p = F.BASE_PARAMS
    z = np.asarray(p["z_feed"], float).copy()
    L, light, rows = p["F"], 0.0, []
    for i in range(len(x) // 2):
        T, P = x[2 * i], x[2 * i + 1]
        beta, xl, y = F._flash(z, T, P)
        Vv = L * beta
        light += Vv * y[0]
        rows.append({"T": T, "P": P, "vapor_kmol_h": Vv})
        L, z = L - Vv, xl
        if L <= 1e-9:
            break
    rec = light / (p["F"] * p["z_feed"][0])
    act = [r for r in rows if r["vapor_kmol_h"] > 1e-9]
    return {"stages": rows, "n_stages": len(x) // 2, "n_stages_with_vapor": len(act),
            "pressures_active": [r["P"] for r in act],
            "n_active_at_lower_pressure_bound": int(sum(r["P"] <= 0.5 + TOL_NEAR * 2.5
                                                        for r in act)),
            "recovery": rec, "recovery_target": p["recovery_target"],
            "recovery_active": abs(rec - p["recovery_target"]) <= TOL_ACTIVE * p["recovery_target"]}


def read_hen(name, x) -> dict:
    import run_hen_fixed_charge as hf
    _, decompose = hf.build(name[4:], "stored")
    dec = decompose(np.asarray(x, float))
    return {"n_units": dec["n_units"], "n_matches_possible": len(x),
            "n_coords_exact_zero": dec["n_zero"], "n_coords_exact_one": dec["n_one"],
            "penalty": dec["penalty"]}


def read_batch(name, x) -> dict:
    from la1.portfolio import batch as B
    n = len(x)
    p = dict(B.BASE_PARAMS)
    p["yield_target"] = B.derive_yield_target(p, n)
    y, _ = B._simulate(np.asarray(x, float), p)
    hot = [float(t) for t in x if t > B.T_REF + 1.0]
    return {"yield": y, "yield_target": p["yield_target"],
            "yield_active": abs(y - p["yield_target"]) <= TOL_ACTIVE * p["yield_target"],
            "n_intervals": n, "n_intervals_heated": len(hot),
            "T_hottest": max(float(t) for t in x)}


def tex_reading(fam: str, r: dict) -> tuple[str, str]:
    """(especificaciones activas, lectura) para la tabla."""
    if fam == "COLUMN":
        act = [s for s, k in (("purity", "purity_active"), ("recovery", "recovery_active"))
               if r[k]]
        return (", ".join(act) or "none",
                f"$R/R_{{\\min}}={r['R_over_Rmin']:.2f}$, $q={r['q']:.2f}$, "
                f"recovery {r['recovery']:.3f}")
    if fam == "REACTOR":
        act = [s for s, k in (("conversion", r["conversion_active"]),
                              ("temperature", r["n_at_temperature_limit"] > 0),
                              ("damping", r["n_at_damping_min"] > 0)) if k]
        heat = (f"; {r['n_jackets_heating']} jacket heats" if r["n_jackets_heating"] else "")
        return (", ".join(act) or "none",
                f"largest reactor {r['largest_volume']:.0f} L; "
                f"{r['n_volumes_at_lower_bound']} of {r['n_reactors']} volumes at 50 L; "
                f"{r['n_coolants_at_upper_bound']} of {r['n_reactors']} coolants at 340 K; "
                f"$T$ from {r['T_min']:.0f} to {r['T_max']:.0f} K; "
                f"conversion {r['conversion']:.3f}; least damping "
                f"{r['min_decay_over_flush']:.2f}{heat}")
    if fam == "FLASH":
        act = "recovery" if r["recovery_active"] else "none"
        ps = ", ".join(f"{v:.2f}" for v in r["pressures_active"])
        return (act, f"{r['n_stages_with_vapor']} of {r['n_stages']} stages with vapor, "
                     f"at {ps} bar")
    if fam == "HEN":
        return ("none" if r["penalty"] == 0 else "approach violated",
                f"{r['n_units']} units; {r['n_coords_exact_zero']} coordinates at 0 and "
                f"{r['n_coords_exact_one']} at 1, of {r['n_matches_possible']}")
    if fam == "BATCH":
        act = "yield" if r["yield_active"] else "none"
        return (act, f"{r['n_intervals_heated']} of {r['n_intervals']} intervals heated, "
                     f"up to {r['T_hottest']:.0f} K; yield {r['yield']:.3f} "
                     f"(target {r['yield_target']:.3f})")
    return ("", STATUS[r["status"]])


def main() -> None:
    bp = best_points()
    insts = _instances()
    # menor valor registrado por cualquiera de los siete optimizadores en las corridas
    # principales: el "mejor diseno" de la tabla sale solo de PSO, CMA-ES y DE, que son
    # los tres con registro punto a punto
    main = pd.read_csv(V3 / "baselines_process_30seeds.csv", float_precision="round_trip")
    min7 = main.groupby("instance").best.min()
    assert set(bp.index) == set(insts) and len(bp) == 19, sorted(set(bp.index) ^ set(insts))
    readers = {"COLUMN": read_column, "REACTOR": read_reactor, "FLASH": read_flash,
               "HEN": read_hen, "BATCH": read_batch}
    out, rows = {}, []
    for name in sorted(bp.index, key=nat):
        rec, inst = bp.loc[name], insts[name]
        x = np.asarray(rec.x, float)
        lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
        y, st = inst.fn(x)
        assert float(y) == float(rec.best), (name, y, rec.best)     # el modelo es el de las corridas
        u = (x - lo) / (hi - lo)
        entry = {"family": inst.domain, "found_by": rec.optimizer, "seed": int(rec.seed),
                 "best": float(rec.best), "d": int(inst.d), "status": int(st),
                 "n_near_lower": int((u <= TOL_NEAR).sum()),
                 "n_near_upper": int((u >= 1.0 - TOL_NEAR).sum()),
                 "x": [float(v) for v in x],
                 "min_over_seven_optimizers": float(min7[name]),
                 "excess_over_min_seven": float(rec.best / min7[name] - 1.0),
                 "is_lowest_recorded": bool(float(rec.best) <= float(min7[name]))}
        if inst.domain in readers:
            entry["reading"] = readers[inst.domain](name, [float(v) for v in x])
            spec, text = tex_reading(inst.domain, entry["reading"])
        else:
            spec, text = tex_reading("STHE", entry)
        out[name] = entry
        rows.append(f"{name.replace('_', chr(92) + '_')} & {rec.optimizer} & {inst.d} & "
                    f"{entry['n_near_lower']} / {entry['n_near_upper']} & {spec} & {text} \\\\")
    fam_sum = {}
    for fam in ("STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH"):
        es = [e for e in out.values() if e["family"] == fam]
        fam_sum[fam] = {"n_coords": int(sum(e["d"] for e in es)),
                        "n_near_bound": int(sum(e["n_near_lower"] + e["n_near_upper"]
                                                for e in es))}
    not_low = {n: e["excess_over_min_seven"] for n, e in out.items() if not e["is_lowest_recorded"]}
    res = {"date": "2026-11-13", "script": "make_si_best_designs.py",
           "n_cases": len(out), "n_not_lowest_recorded": len(not_low),
           "not_lowest_recorded": not_low,
           "max_excess_over_min_seven": max(not_low.values()) if not_low else 0.0,
           "n_status_not_clean": int(sum(e["status"] != 0 for e in out.values())),
           "tol_near_bound": TOL_NEAR, "tol_active_spec": TOL_ACTIVE,
           "by_family": fam_sum, "cases": out}
    OUT_JSON.write_text(json.dumps(res, indent=1, default=lambda o: o.item()),
                        encoding="utf-8")
    OUT_TEX.write_text(
        "% Generada por make_si_best_designs.py desde results/v3/pso_boundary_runs_a.csv.gz\n"
        "\\begin{tabular}{llrl>{\\raggedright\\arraybackslash}p{2.1cm}"
        ">{\\raggedright\\arraybackslash}p{6.6cm}}\n\\toprule\n"
        "Base case & found by & $d$ & at bounds & active specifications & reading \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    for fam, v in fam_sum.items():
        print(f"{fam:8s} coordenadas cerca de una cota: {v['n_near_bound']} de {v['n_coords']}")
    print("->", OUT_JSON.relative_to(HERE), "y", OUT_TEX.relative_to(HERE))


if __name__ == "__main__":
    main()
