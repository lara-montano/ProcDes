"""Dispersion de variantes de FLASH — la familia que falto en run_dispersion_all.py.

La auditoria adversarial del 2026-08-03 (hallazgo 9) detecto que el test de
dispersion cubrio cinco de las seis familias y el manuscrito no declaraba la
exclusion. Este script cierra el hueco con el MISMO protocolo pre-declarado de
`run_dispersion_all.py`: features utilizables estandarizadas sobre la familia
(base + variantes), d_var = mediana entre variantes del mismo caso base,
d_case = mediana entre casos base distintos, umbral RATIO < 0.25 = apelmazadas.
El desenlace se reporta salga como salga, igual que el fallo de HEN.

Salida: results/v3/flash_dispersion.json
Uso:    ~/.venvs/la1/bin/python run_dispersion_flash.py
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

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio import flash
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_REPS = 3
N_PER_CASE = 8
RATIO_CLUMPED = 0.25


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
    base = flash.load_all()
    variants, dropped = flash.load_variants(N_PER_CASE)
    print(f"FLASH: {len(base)} casos base, {len(variants)}/{len(base)*N_PER_CASE} "
          f"variantes validas ({len(dropped)} degeneradas)")

    rows = []
    for inst in base + variants:
        rows += features_of(inst)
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
    d_var = float(np.median(within))
    d_case = float(np.median(between))
    ratio = d_var / d_case
    verdict = "APELMAZADAS" if ratio < RATIO_CLUMPED else "DISPERSAS"

    out = {"fecha": "2026-08-03", "script": "run_dispersion_flash.py",
           "protocolo": "identico a run_dispersion_all.py (umbral 0.25 pre-declarado)",
           "n_base": len(base), "n_variants": len(variants),
           "n_features_con_varianza": int(Z.shape[1]),
           "d_var": d_var, "d_case": d_case, "ratio": ratio, "verdict": verdict}
    (RESULTS / "v3" / "flash_dispersion.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))
    print(f"  d_var={d_var:.3f}  d_case={d_case:.3f}  ratio={ratio:.3f}  -> {verdict}")
    print("-> results/v3/flash_dispersion.json")


if __name__ == "__main__":
    main()
