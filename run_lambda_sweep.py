"""Sensibilidad del paisaje al peso de penalizacion lambda.

PREGUNTA QUE RESUELVE
---------------------
En instancias donde el muestreo uniforme casi nunca cae en la region factible
(HEN_5H5C: 0 puntos limpios en 4096), el objetivo es TAC + lambda * violacion en
practicamente todo el dominio. Si las features se mueven mucho al cambiar lambda,
el instance space estaria separando politicas de penalizacion en vez de problemas.

COMO SE MIDE
------------
lambda se barre en multiplos de la escala de costo de CADA instancia (factor x
TAC de referencia), de modo que el barrido es comparable entre instancias.

Para cada factor se calculan las features utilizables, se estandarizan con la
media y desviacion de todas las instancias en el factor de referencia, y se
comparan dos distancias en ese espacio:

    d_intra  desplazamiento del centroide de una instancia al mover lambda
    d_inter  distancia mediana entre centroides de instancias distintas

Si d_intra / d_inter << 1, el mapa lo dictan los problemas y no lambda.

Uso:  ~/.venvs/la1/bin/python run_lambda_sweep.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio.hen import load_hen
from la1.portfolio.sthe import CASES as STHE_CASES
from la1.portfolio.sthe import load_sthe
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

FACTORS = (0.1, 1.0, 10.0, 100.0, 1000.0)
REF_FACTOR = 10.0          # el que usa el portafolio
N_REPS = 3
HEN_CASES = ("2H2C", "3H3C", "5H5C")


def sthe_scale(case_name: str, n: int = 256) -> float:
    """Escala de costo de una instancia STHE: mediana del objetivo sin penalizar."""
    inst = load_sthe(case_name, lam=0.0)
    X = sobol_design(inst.bounds, n, seed=99)
    y = inst.evaluate(X).y
    return float(np.nanmedian(y))


def build(name: str, factor: float, scales: dict):
    if name in HEN_CASES:
        return load_hen(name, penalty_factor=factor)
    return load_sthe(name, lam=factor * scales[name])


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    print(f"Features utilizables en uso: {len(usable)}")

    scales = {c: sthe_scale(c) for c in STHE_CASES}
    names = list(STHE_CASES) + list(HEN_CASES)

    rows = []
    for name in names:
        d = build(name, REF_FACTOR, scales).d
        n = budgets_for(d)[-1]
        print(f"{name}  d={d}  n={n}")
        for factor in FACTORS:
            inst = build(name, factor, scales)
            for rep in range(N_REPS):
                X = sobol_design(inst.bounds, n, seed=1000 * rep + 7)
                res = inst.evaluate(X)
                v = res.viable
                if v.sum() < 20:
                    continue
                feats = cheap_features(normalize(X[v], inst.bounds), res.y[v])
                feats.pop("_failed_blocks", None)
                feats.pop("_skipped_blocks", None)
                row = {"instance": name, "factor": factor, "rep": rep}
                row.update({k: feats.get(k, np.nan) for k in usable})
                rows.append(row)
        print(f"  {name}: {len(FACTORS)} valores de lambda listos")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "lambda_sweep.csv", index=False)

    # ---- Estandarizacion con el factor de referencia
    ref = df[df["factor"] == REF_FACTOR][usable]
    mu, sd = ref.mean(), ref.std().replace(0.0, np.nan)
    Z = (df[usable] - mu) / sd
    Z = Z.loc[:, Z.notna().all()]          # descarta features constantes en la referencia
    Zdf = pd.concat([df[["instance", "factor"]], Z], axis=1)
    cols = list(Z.columns)
    print(f"\nFeatures con varianza utilizable entre instancias: {len(cols)}/{len(usable)}")

    cent = Zdf.groupby(["instance", "factor"])[cols].mean()

    # d_inter: entre instancias, en el factor de referencia
    ref_cent = cent.xs(REF_FACTOR, level="factor")
    inter = [np.linalg.norm(ref_cent.iloc[i] - ref_cent.iloc[j])
             for i in range(len(ref_cent)) for j in range(i + 1, len(ref_cent))]
    d_inter = float(np.median(inter))

    print(f"\nd_inter (mediana entre instancias, factor {REF_FACTOR:g}): {d_inter:.3f}")
    print("\n=== Desplazamiento por lambda, por instancia ===")
    out = []
    for name in names:
        c = cent.loc[name]
        ref_row = c.loc[REF_FACTOR]
        d_intra = float(max(np.linalg.norm(c.loc[f] - ref_row) for f in FACTORS))
        ratio = d_intra / d_inter
        out.append({"instance": name, "d_intra": d_intra, "d_inter": d_inter,
                    "ratio": ratio})
        print(f"  {name:12s} d_intra={d_intra:7.3f}   d_intra/d_inter={ratio:6.2f}")

    (RESULTS / "lambda_sweep_summary.json").write_text(json.dumps(
        {"factors": list(FACTORS), "ref_factor": REF_FACTOR, "n_reps": N_REPS,
         "d_inter": d_inter, "per_instance": out,
         "features_used": cols}, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        c = cent.loc[name]
        ref_row = c.loc[REF_FACTOR]
        ax.plot(FACTORS, [np.linalg.norm(c.loc[f] - ref_row) for f in FACTORS],
                marker="o", label=name)
    ax.axhline(d_inter, color="k", ls="--", lw=1,
               label=f"distancia mediana entre instancias ({d_inter:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("λ / escala de costo de la instancia")
    ax.set_ylabel("desplazamiento del centroide (unidades estandarizadas)")
    ax.set_title("Sensibilidad del paisaje al peso de penalización")
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "lambda_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "lambda_sensitivity.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
