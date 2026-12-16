"""Tamanos de efecto de las pruebas por caso base que cita el manuscrito.

MOTIVO
------
El texto da el p de la prueba de Friedman y de las pruebas de rangos con signo. Este script
agrega sus tamanos de efecto: la W de concordancia de Kendall para Friedman y la correlacion
biserial por rangos de pares (matched-pairs rank-biserial, r) para cada prueba de rangos con
signo. No define pruebas nuevas: reproduce los p guardados y se detiene si alguno no coincide.

DEFINICIONES
------------
W de Kendall: chi2 / (N (k - 1)), con N = 19 casos base y k = 7 metodos.
r: (T+ - T-) / (T+ + T-), donde T+ y T- son las sumas de rangos de las diferencias no nulas
a favor y en contra. En PSO contra CMA-ES, r positiva favorece a PSO. En la escala unitaria,
r positiva favorece a CMA-ES en escala unitaria. Con empates en |d| se usan rangos medios.

Entradas: a2_posthoc.json, sensitivity_extras.json, hen_fixed_charge.json,
scaling_clusters.json y performance_profiles.json. Salida: results/v3/effect_sizes.json
Uso:    ~/.venvs/la1/bin/python run_effect_sizes.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import run_sensitivity_extras as rse  # carga las corridas guardadas; no corre su main()

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"


def rank_biserial(d) -> dict:
    """d: diferencias por caso base, positivas a favor."""
    d = np.asarray(d, float)
    d = d[d != 0]
    r = sps.rankdata(np.abs(d))
    tp, tm = float(r[d > 0].sum()), float(r[d < 0].sum())
    return {"n_nonzero": int(len(d)), "up": int((d > 0).sum()), "down": int((d < 0).sum()),
            "T_plus": tp, "T_minus": tm, "r": (tp - tm) / (tp + tm)}


def gaps_by_case(df_p):
    """Misma brecha mediana por caso base que run_sensitivity_extras.gap_wilcoxon."""
    base = sorted(i for i in df_p.instance.unique() if "_v" not in i)
    d = df_p[df_p.instance.isin(base)]
    fstar = d.groupby("instance").best.min()
    g = d.assign(gap=(d.best - d.instance.map(fstar)) / d.instance.map(fstar).abs())
    return g.groupby(["instance", "optimizer"]).gap.median().unstack()


def main() -> None:
    A2 = json.loads((V3 / "a2_posthoc.json").read_text())
    X = json.loads((V3 / "sensitivity_extras.json").read_text())["readings"]
    SC = json.loads((V3 / "scaling_clusters.json").read_text())
    PP = json.loads((V3 / "performance_profiles.json").read_text())

    fr = A2["i_friedman_posthoc"]
    chi2, N, k = fr["friedman"]["chi2"], fr["N"], fr["k"]
    out = {"script": "run_effect_sizes.py",
           "friedman": {"chi2": chi2, "df": k - 1, "N": N, "k": k, "p": fr["friedman"]["p"],
                        "kendall_W": chi2 / (N * (k - 1))},
           "pso_vs_cmaes_gap": {}, "unit_scaling": {}, "profiles": {}}

    # PSO contra CMA-ES sobre la brecha mediana por caso base, en cada analisis
    frames = {name: (rse.READINGS[name][0], v["wilcoxon_gap_pso_cmaes_base"]) for name, v in X.items()}
    sat = rse.rd(V3 / "hen_saturating_30seeds.csv")[["instance", "optimizer", "seed", "best"]]
    pr_sat = pd.concat([rse.pr[~rse.pr.instance.isin(set(sat.instance))], sat], ignore_index=True)
    HS = json.loads((V3 / "hen_fixed_charge.json").read_text())["suite_reading"]
    frames["hen_saturating"] = (pr_sat, HS["wilcoxon_gap_pso_cmaes_base"])
    for name, (df_p, w) in frames.items():
        gm = gaps_by_case(df_p)
        s = rank_biserial((gm["CMA-ES"] - gm["PSO"]).to_numpy())
        assert min(s["T_plus"], s["T_minus"]) == w["W"], name
        assert s["up"] == w["n_pso_lower_gap"] and s["down"] == w["n_cmaes_lower_gap"], name
        out["pso_vs_cmaes_gap"][name] = {**s, "W": w["W"], "p": w["p"]}
    assert out["pso_vs_cmaes_gap"]["stored"]["W"] == A2["ii_wilcoxon_gap_pso_cmaes"]["stat"]

    # Escala unitaria de CMA-ES por caso base (cuota y brecha)
    P = SC["por_caso_base"]
    dW = {c: P[c]["dW"] for c in P}
    dg = {c: -P[c]["cambio_brecha"] for c in P}        # positivo: mejora
    out_sthe = [c for c in P if P[c]["familia"] != "STHE"]
    for key, d, ref in (
            ("win_share_19", list(dW.values()), SC["cuota"]["wilcoxon_19"]),
            ("win_share_outside_STHE", [dW[c] for c in out_sthe], SC["cuota"]["C1_wilcoxon_sin_STHE"]),
            ("gap_outside_STHE", [dg[c] for c in out_sthe], SC["brecha"]["C2_wilcoxon_sin_STHE"])):
        s = rank_biserial(d)
        assert min(s["T_plus"], s["T_minus"]) == ref["W"], key
        assert s["n_nonzero"] == ref["n_nonzero"], key
        out["unit_scaling"][key] = {**s, "W": ref["W"], "p": ref["p"]}

    # Perfiles de desempeno: los tres r ya estan guardados; se comprueban
    for key, v in PP["pruebas"].items():
        s = rank_biserial(list(v["d_por_caso_base"].values()))
        assert abs(s["r"] - v["wilcoxon"]["rank_biserial"]) < 1e-12, key
        out["profiles"][key] = {**s, "p": v["wilcoxon"]["p"]}

    rs = [v["r"] for v in out["pso_vs_cmaes_gap"].values()]
    out["pso_vs_cmaes_gap_range"] = {"r_min": min(rs), "r_max": max(rs),
                                     "abs_r_max": max(abs(r) for r in rs)}
    (V3 / "effect_sizes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("Friedman", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in out["friedman"].items()})
    for blk in ("pso_vs_cmaes_gap", "unit_scaling", "profiles"):
        for key, v in out[blk].items():
            print(f"{blk:18s} {key:24s} n={v['n_nonzero']:2d} {v['up']}/{v['down']} r={v['r']:+.3f} p={v['p']:.4f}")
    print(out["pso_vs_cmaes_gap_range"])


if __name__ == "__main__":
    main()
