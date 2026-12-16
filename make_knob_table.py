"""Las tres perillas en la MISMA vara.

Los tres experimentos (lambda, variantes parametricas, codificacion) ya estan
corridos, pero cada uno se normalizo a su manera: el barrido de lambda uso una
d_inter agrupada sobre HEN+STHE, mientras que los otros dos usan una d_case por
familia. Comparar 0.03 contra 0.63 asi seria trampa.

Este script re-analiza los tres desde sus CSV crudos con UNA sola convencion:

    estandarizar las features utilizables DENTRO de cada familia
    d_knob  = distancia mediana entre configuraciones de la perilla, mismo caso
    d_case  = distancia mediana entre casos distintos de esa familia
    razon   = d_knob / d_case

Asi el numero contesta siempre la misma pregunta: mover esta perilla, ¿aleja la
instancia tanto como cambiar de problema?

Uso:  ~/.venvs/la1/bin/python make_knob_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

LAMBDA_FAMILY = {"2H2C": "HEN", "3H3C": "HEN", "5H5C": "HEN",
                 "CASE1": "STHE", "CASE2": "STHE", "CASE3": "STHE",
                 "CASE4": "STHE"}
PLAUSIBLE = [1.0, 10.0, 100.0]     # banda declarada en piloto_resultados.md 10.3


def ratio(M: pd.DataFrame, case: np.ndarray, knob: np.ndarray) -> tuple:
    """M: filas = configuraciones, ya promediadas sobre replicas."""
    Z = ((M - M.mean()) / M.std().replace(0.0, np.nan)).dropna(axis=1)
    V = Z.to_numpy(float)
    D = np.linalg.norm(V[:, None] - V[None, :], axis=2)
    n = len(V)
    same = [D[i, j] for i in range(n) for j in range(n)
            if i < j and case[i] == case[j] and knob[i] != knob[j]]
    diff = [D[i, j] for i in range(n) for j in range(n) if i < j and case[i] != case[j]]
    d_k = float(np.median(same)) if same else float("nan")
    d_c = float(np.median(diff)) if diff else float("nan")
    return d_k, d_c, (d_k / d_c if d_c else float("nan")), int(Z.shape[1])


def from_lambda(usable, factors=None) -> dict:
    df = pd.read_csv(RESULTS / "lambda_sweep.csv")
    if factors is not None:
        df = df[df.factor.isin(factors)]
    df["family"] = df.instance.map(LAMBDA_FAMILY)
    cols = [c for c in usable if c in df.columns]
    out = {}
    for fam, g in df.groupby("family"):
        M = g.groupby(["instance", "factor"])[cols].mean()
        case = np.array([i for i, _ in M.index])
        knob = np.array([f for _, f in M.index])
        d_k, d_c, r, nf = ratio(M, case, knob)
        out[fam] = {"d_knob": d_k, "d_case": d_c, "ratio": r, "n_features": nf}
    return out


def from_csv(path: Path, usable, knob_col: str, case_col: str) -> dict:
    df = pd.read_csv(RESULTS / path)
    cols = [c for c in usable if c in df.columns]
    out = {}
    for fam, g in df.groupby("family"):
        M = g.groupby([case_col, knob_col])[cols].mean()
        case = np.array([c for c, _ in M.index])
        knob = np.array([k for _, k in M.index])
        d_k, d_c, r, nf = ratio(M, case, knob)
        out[fam] = {"d_knob": d_k, "d_case": d_c, "ratio": r, "n_features": nf}
    return out


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)

    # variantes: el nombre lleva "_v<k>"; el caso es el prefijo
    var = pd.read_csv(RESULTS / "dispersion_all_features.csv")
    var["case"] = var.instance.str.split("_v").str[0]
    var["knob"] = np.where(var.instance.str.contains("_v"),
                           var.instance.str.split("_v").str[-1], "base")
    var.to_csv(RESULTS / "_tmp_var.csv", index=False)

    knobs = {
        "lambda (x10^4)": from_lambda(usable),
        "lambda (x10^2, banda plausible)": from_lambda(usable, PLAUSIBLE),
        "variante parametrica": from_csv(Path("_tmp_var.csv"), usable, "knob", "case"),
        "codificacion": from_csv(Path("encoding_dispersion_features.csv"), usable,
                                 "encoding", "case"),
    }
    (RESULTS / "_tmp_var.csv").unlink()

    fams = ["HEN", "STHE", "COLUMN", "REACTOR", "BATCH"]
    print(f"\n{'perilla':34s} " + " ".join(f"{f:>8s}" for f in fams))
    print("-" * (34 + 9 * len(fams)))
    for name, res in knobs.items():
        cells = []
        for f in fams:
            cells.append(f"{res[f]['ratio']:>8.2f}" if f in res else f"{'--':>8s}")
        print(f"{name:34s} " + " ".join(cells))

    (RESULTS / "knob_comparison.json").write_text(
        json.dumps(knobs, indent=2), encoding="utf-8")
    print("\nresults/knob_comparison.json escrito.")


if __name__ == "__main__":
    main()
