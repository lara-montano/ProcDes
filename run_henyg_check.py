"""¿La rugosidad de HEN es fisica o la pone nuestra codificacion?

§4.3 del manuscrito deja abierta la sub-pregunta: HEN es la familia con mayor
efecto de codificacion (0.63), asi que "part of what makes it rugged may be our
encoding rather than the physics". Este experimento la responde con la
codificacion B (Yee-Grossmann con reparacion por biseccion, factible por
construccion), que ya existe en `la1.portfolio.hen.load_all_yg()`:

  1. features de HENYG_{2H2C,3H3C,5H5C} con el protocolo estandar (40d, 3 semillas)
  2. colocacion en el instance space EXISTENTE (media/desv del conjunto original;
     no se re-ajusta nada) y vecino BBOB mas cercano
  3. baselines: los mismos 5 optimizadores x 10 semillas x presupuesto 100d

Lecturas posibles, decididas ANTES de correr:
  - HENYG mapea a f16/f21/f23 Y PSO gana     -> la rugosidad es fisica
  - HENYG sale de la region rugosa           -> la rugosidad la ponia la codificacion
  - resultado mixto                          -> se reporta tal cual

Los HENYG NO entran a la suite ni a ningun estadistico de las 168; esto es un
control, igual que los pares de §3.3.

Uso:  PYTHONHASHSEED=12345 ~/.venvs/la1/bin/python run_henyg_check.py
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio import hen
from la1.sampling import budgets_for, sobol_design
from run_baselines import N_SEEDS, OPTIMIZERS, budget_for

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUGGED = {"f16", "f21", "f23"}
N_REPS = 3


def features_of(inst) -> list[dict]:
    n = budgets_for(inst.d)[-1]
    rows = []
    for rep in range(N_REPS):
        X = sobol_design(inst.bounds, n, seed=1000 * rep + 7)
        res = inst.evaluate(X)
        v = res.viable
        if v.sum() < 20:
            continue
        f = cheap_features(normalize(X[v], inst.bounds), res.y[v])
        f.pop("_failed_blocks", None)
        f.pop("_skipped_blocks", None)
        rows.append({"instance": inst.name, "rep": rep, **f})
    return rows


def main() -> None:
    insts = hen.load_all_yg()
    out: dict = {}

    # ---- 1. features -------------------------------------------------------
    print("=== 1. Features de HENYG (protocolo estandar) ===", flush=True)
    frows = []
    for inst in insts:
        t0 = time.time()
        r = features_of(inst)
        frows += r
        print(f"  {inst.name:14s} d={inst.d:3d}  reps={len(r)}  "
              f"{time.time()-t0:6.1f}s", flush=True)
    fdf = pd.DataFrame(frows)
    fdf.to_csv(RESULTS / "henyg_features.csv", index=False)

    # ---- 2. colocacion en el espacio EXISTENTE -----------------------------
    print("\n=== 2. Vecino mas cercano en el espacio existente ===", flush=True)
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    ref = pd.read_csv(RESULTS / "instance_space_features.csv")
    M = ref.groupby(["instance", "domain"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    cols = [c for c, k in zip(usable, keep) if k]
    mu = M[cols].mean()
    sd = M[cols].std()
    Z = ((M[cols] - mu) / sd).to_numpy(float)
    isb = M.domain.eq("BBOB").to_numpy()
    names = M.instance.to_numpy()

    H = fdf.groupby("instance")[usable].mean()
    missing = [c for c in cols if not np.isfinite(H[c]).all()]
    if missing:
        print(f"  AVISO: {len(missing)} features no finitas en HENYG, "
              f"se excluyen del calculo: {missing}")
        cols_eff = [c for c in cols if c not in missing]
    else:
        cols_eff = cols
    Zr = ((M[cols_eff] - M[cols_eff].mean()) / M[cols_eff].std()).to_numpy(float)
    Hz = ((H[cols_eff] - M[cols_eff].mean()) / M[cols_eff].std()).to_numpy(float)

    nn_rows = []
    for i, name in enumerate(H.index):
        d_all = np.linalg.norm(Zr - Hz[i], axis=1)
        j_bb = np.where(isb)[0][np.argmin(d_all[isb])]
        j_any = int(np.argmin(d_all))
        fn = re.search(r"(f\d+)", names[j_bb]).group(1)
        nn_rows.append({"instance": name, "nn_bbob": names[j_bb], "fn": fn,
                        "rugged": fn in RUGGED, "d_bbob": float(d_all[j_bb]),
                        "nn_any": names[j_any], "d_any": float(d_all[j_any])})
        print(f"  {name:14s} -> BBOB {names[j_bb]:16s} ({fn}, "
              f"{'RUGOSA' if fn in RUGGED else 'no rugosa'})  d={d_all[j_bb]:.2f}"
              f"   | vecino global: {names[j_any]} (d={d_all[j_any]:.2f})",
              flush=True)
    out["features_used"] = len(cols_eff)
    out["nn"] = nn_rows

    # ---- 3. baselines ------------------------------------------------------
    print("\n=== 3. Baselines (5 optimizadores x 10 semillas) ===", flush=True)
    rows = []
    for inst in insts:
        b = budget_for(inst.d)
        t0 = time.time()
        for oname, fn in OPTIMIZERS.items():
            for seed in range(N_SEEDS):
                best = fn(inst, b, seed)
                rows.append({"instance": inst.name, "d": inst.d, "budget": b,
                             "optimizer": oname, "seed": seed, "best": best})
        print(f"  {inst.name:14s} d={inst.d:3d} budget={b:5d}  "
              f"{time.time()-t0:6.1f}s", flush=True)
    bdf = pd.DataFrame(rows)
    bdf.to_csv(RESULTS / "henyg_baselines.csv", index=False)

    med = bdf.groupby(["instance", "optimizer"])["best"].median().unstack()
    bk = med.min(axis=1)
    gaps = (med.sub(bk, axis=0)).div(bk.abs().clip(lower=1e-12), axis=0)
    winners = med.idxmin(axis=1)
    print("\n  Brecha relativa mediana al mejor conocido:")
    print(gaps.round(3).to_string())
    print("\n  Ganador por instancia:")
    for n, w in winners.items():
        print(f"    {n:14s} {w}")
    out["winners"] = winners.to_dict()
    out["gaps"] = json.loads(gaps.round(4).to_json())

    # comparacion con la codificacion A (de la corrida oficial)
    base = pd.read_csv(RESULTS / "baselines.csv")
    base = base[base.instance.isin(["HEN_2H2C", "HEN_3H3C", "HEN_5H5C"])]
    medA = base.groupby(["instance", "optimizer"])["best"].median().unstack()
    out["winners_encoding_A"] = medA.idxmin(axis=1).to_dict()

    # ---- veredicto ---------------------------------------------------------
    n_rug = sum(r["rugged"] for r in nn_rows)
    n_pso = sum(w == "PSO" for w in winners)
    print(f"\n=== VEREDICTO ===")
    print(f"  rugosas: {n_rug}/3   gana PSO: {n_pso}/3")
    if n_rug == 3 and n_pso == 3:
        v = ("La codificacion B conserva la region rugosa y el ganador: "
             "la rugosidad es fisica, no artefacto de la codificacion A.")
    elif n_rug == 0:
        v = ("La codificacion B SALE de la region rugosa: la rugosidad "
             "la ponia la codificacion. Cambia la lectura de §4.3.")
    else:
        v = "Resultado mixto: reportar caso por caso."
    print(f"  {v}")
    out["n_rugged"] = n_rug
    out["n_pso_wins"] = int(n_pso)
    out["verdict"] = v

    (RESULTS / "henyg_check.json").write_text(json.dumps(out, indent=2),
                                              encoding="utf-8")
    print("\nresults/henyg_check.json escrito.")


if __name__ == "__main__":
    main()
