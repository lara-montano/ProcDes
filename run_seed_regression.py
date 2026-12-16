"""Regresion por semillas: corrida de 30 semillas (v3) contra la de 10 (julio).

Las semillas 0-9 de la corrida v3 deben reproducir la corrida de 10 semillas,
porque cada corrida es determinista por semilla. Este script compara, por
optimizador, cada (instancia, semilla) comun:
  proceso   results/v3/baselines_process_30seeds.csv  vs  results/baselines.csv
  HENYG     (mismo CSV v3)                            vs  results/henyg_baselines.csv
  BBOB i1   results/v3/baselines_bbob5_30seeds.csv    vs  results/baselines_bbob.csv
y cuenta las corridas bit a bit iguales, la diferencia relativa maxima y los
ganadores (mediana sobre las semillas 0-9) que cambian.

Las filas STHE, COLUMN, FLASH y REACTOR de las dos corridas se produjeron juntas,
asi que su coincidencia no es una prueba independiente: el script las reporta
aparte. La comparacion independiente de proceso cubre HEN y BATCH.

NOTA: el archivo de 10 semillas se reescribio en julio tras leerlo
con el lector por defecto de pandas (run_baselines_extend.py, rerun_de.py), que
no redondea correctamente. Por eso DE, PSO, Nelder-Mead y la busqueda aleatoria
coinciden bit a bit solo en parte de las filas viejas y el resto difiere en la
ultima cifra. `run_seed_regression_recheck.py` repite corridas y prueba que la
diferencia esta en el archivo y no en las corridas.

Uso:  ~/.venvs/la1/bin/python run_seed_regression.py [--root DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RT = dict(float_precision="round_trip")


def compare(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    m = new.merge(old, on=["instance", "optimizer", "seed"], suffixes=("_new", "_old"))
    rel = (m.best_new - m.best_old).abs() / m.best_old.abs().clip(lower=1e-12)
    by_opt = {}
    for o, g in m.assign(rel=rel).groupby("optimizer"):
        by_opt[o] = {"n": int(len(g)), "bit_identical": int((g.best_new == g.best_old).sum()),
                     "max_rel_diff": float(g.rel.max())}
    w_new = new.groupby(["instance", "optimizer"]).best.median().unstack().idxmin(axis=1)
    w_old = old.groupby(["instance", "optimizer"]).best.median().unstack().idxmin(axis=1)
    common = w_new.index.intersection(w_old.index)
    changed = sorted(i for i in common if w_new[i] != w_old[i])
    return {"n_runs": int(len(m)), "by_optimizer": by_opt,
            "n_instances": int(len(common)), "changed_winners": changed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()
    res = a.root / "results"
    v3p = pd.read_csv(res / "v3" / "baselines_process_30seeds.csv", **RT)
    v3p = v3p[v3p.seed < 10]
    v3b = pd.read_csv(res / "v3" / "baselines_bbob5_30seeds.csv", **RT)
    v3b = v3b[(v3b.seed < 10) & v3b.instance.str.contains("_i1_")].copy()
    v3b["instance"] = v3b.instance.str.replace("_i1_", "_", regex=False)
    old_p = pd.read_csv(res / "baselines.csv", **RT)
    old_y = pd.read_csv(res / "henyg_baselines.csv", **RT)
    old_b = pd.read_csv(res / "baselines_bbob.csv", **RT)
    regen = ("STHE_", "COL_", "FLASH_", "CSTR_")       # producidas junto con la de 30
    is_regen = v3p.instance.str.startswith(regen)
    is_yg = v3p.instance.str.startswith("HENYG")
    old_regen = old_p.instance.str.startswith(regen)
    out = {
        "script": "run_seed_regression.py",
        "regenerated_prefixes": list(regen),
        "process_independent": compare(v3p[~is_regen & ~is_yg], old_p[~old_regen]),
        "process_regenerated_together": compare(v3p[is_regen], old_p[old_regen]),
        "henyg": compare(v3p[is_yg], old_y),
        "bbob_i1": compare(v3b, old_b),
    }
    parts = ("process_independent", "process_regenerated_together", "henyg", "bbob_i1")
    out["total_runs"] = int(sum(out[k]["n_runs"] for k in parts))
    out["total_runs_independent"] = int(sum(out[k]["n_runs"] for k in parts
                                            if k != "process_regenerated_together"))
    # resumen por optimizador sobre las comparaciones independientes
    agg: dict = {}
    for k in parts:
        if k == "process_regenerated_together":
            continue
        for o, v in out[k]["by_optimizer"].items():
            a_ = agg.setdefault(o, {"n": 0, "bit_identical": 0, "max_rel_diff": 0.0})
            a_["n"] += v["n"]
            a_["bit_identical"] += v["bit_identical"]
            a_["max_rel_diff"] = max(a_["max_rel_diff"], v["max_rel_diff"])
    for o, a_ in agg.items():
        a_["frac_bit_identical"] = a_["bit_identical"] / a_["n"]
    out["independent_by_optimizer"] = agg
    for k in parts:
        r = out[k]
        worst = {o: f"{v['bit_identical']}/{v['n']} max {v['max_rel_diff']:.1e}"
                 for o, v in r["by_optimizer"].items()}
        print(f"{k:32s} runs={r['n_runs']:6d} changed winners={r['changed_winners']}")
        print("   ", worst)
    print("total:", out["total_runs"], "independent:", out["total_runs_independent"])
    if a.root.resolve() == Path(__file__).resolve().parent:
        (res / "v3" / "seed_regression.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
