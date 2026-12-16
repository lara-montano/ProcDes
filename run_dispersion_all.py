"""Dispersion de variantes parametricas por familia.

Generaliza `run_variant_dispersion.py` (que solo cubria STHE) a cinco familias.
La pregunta es la misma: ¿una variante es una instancia nueva o la misma con
ruido? Y ademas: ¿el resultado de STHE se generaliza, o depende de la familia?

HEN y BATCH entraron el 2026-07-27, cuando la comparacion de perillas
(make_knob_table.py) necesito la fila de variantes para esas dos familias. Son
las caras del portafolio: HEN_5H5C son 4096 evaluaciones x 3 replicas x 9
instancias.

Metricas por familia, en el espacio de las features utilizables estandarizado
SOBRE ESA FAMILIA (base + variantes):

    d_var   distancia mediana entre variantes del mismo caso base
    d_case  distancia mediana entre casos base distintos
    ratio   d_var / d_case

Uso:  ~/.venvs/la1/bin/python run_dispersion_all.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio import batch, column, hen, reactor, sthe
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
N_PER_CASE = 8
N_REPS = 3
RATIO_CLUMPED = 0.25          # umbral pre-declarado de "apelmazadas"

FAMILIES = {
    "STHE": (sthe.load_all, sthe.load_variants),
    "COLUMN": (column.load_all, column.load_variants),
    "REACTOR": (reactor.load_all, reactor.load_variants),
    # HEN y BATCH se agregaron despues (2026-07-27) para que make_knob_table.py
    # pueda comparar las tres perillas -- lambda, variante, codificacion -- sobre
    # una misma familia. HEN es la unica que las tiene las tres.
    "HEN": (hen.load_all, hen.load_variants),
    "BATCH": (batch.load_all, batch.load_variants),
}


def features_of(inst, n_reps: int = N_REPS) -> list[dict]:
    n = budgets_for(inst.d)[-1]
    rows = []
    for rep in range(n_reps):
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


def base_of(name: str) -> str:
    return name.split("_v")[0]


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    out = {}
    all_rows = []

    for fam, (load_base, load_vars) in FAMILIES.items():
        base = load_base()
        variants, dropped = load_vars(N_PER_CASE)
        n_cand = len(base) * N_PER_CASE
        print(f"\n=== {fam} ===")
        print(f"  {len(base)} casos base, {len(variants)}/{n_cand} variantes validas "
              f"({len(dropped)} degeneradas: {dropped})")

        rows = []
        for inst in base + variants:
            r = features_of(inst)
            rows += r
            all_rows += [dict(family=fam, **x) for x in r]
        df = pd.DataFrame(rows)

        M = df.groupby("instance")[usable].mean()
        Z = ((M - M.mean()) / M.std().replace(0.0, np.nan)).dropna(axis=1)
        names = list(Z.index)
        A = Z.to_numpy(float)
        D = np.linalg.norm(A[:, None] - A[None, :], axis=2)
        groups = [base_of(n) for n in names]
        gset = sorted(set(groups))
        idx = {g: [i for i, gg in enumerate(groups) if gg == g] for g in gset}

        within = [D[i, j] for g in gset for i in idx[g] for j in idx[g] if i < j]
        between = [D[i, j] for a in gset for b in gset if a < b
                   for i in idx[a] for j in idx[b]]
        d_var = float(np.median(within)) if within else float("nan")
        d_case = float(np.median(between)) if between else float("nan")
        ratio = d_var / d_case if d_case else float("nan")

        print(f"  features con varianza: {Z.shape[1]}/{len(usable)}")
        print(f"  d_var={d_var:.3f}  d_case={d_case:.3f}  ratio={ratio:.3f}")
        for g in gset:
            w = [D[i, j] for i in idx[g] for j in idx[g] if i < j]
            print(f"    {g:20s} mediana entre variantes = "
                  f"{np.median(w):6.3f}  (n={len(idx[g])})")
        verdict = "APELMAZADAS" if ratio < RATIO_CLUMPED else "DISPERSAS"
        print(f"  VEREDICTO: {verdict}")

        out[fam] = {"n_base": len(base), "n_variants": len(variants),
                    "n_dropped": len(dropped), "dropped": dropped,
                    "frac_degenerate": len(dropped) / n_cand,
                    "n_features_var": int(Z.shape[1]),
                    "d_var": d_var, "d_case": d_case, "ratio": ratio,
                    "verdict": verdict}

    pd.DataFrame(all_rows).to_csv(RESULTS / "dispersion_all_features.csv", index=False)
    (RESULTS / "dispersion_all.json").write_text(json.dumps(out, indent=2),
                                                 encoding="utf-8")

    print("\n=== RESUMEN ===")
    print(f"{'familia':10s} {'variantes':>10s} {'degen.':>8s} {'d_var/d_case':>13s}  veredicto")
    for fam, r in out.items():
        print(f"{fam:10s} {r['n_variants']:>10d} {r['frac_degenerate']:>7.1%} "
              f"{r['ratio']:>13.3f}  {r['verdict']}")


if __name__ == "__main__":
    main()
