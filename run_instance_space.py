"""Proyeccion al instance space: instancias de proceso frente a BBOB.

Pregunta: los problemas de diseno de proceso, ¿caen donde caen los benchmarks
sinteticos con los que se justifican los optimizadores que usamos?

PROTOCOLO IDENTICO PARA AMBOS LADOS
-----------------------------------
Mismo muestreo Sobol, mismo presupuesto por dimension (40*d), mismas 22 features
utilizables (cobertura + estabilidad + invariancia de escala), misma
normalizacion de X a [0,1]^d. Las dimensiones de BBOB se eligen para replicar las
del portafolio de proceso: asi la comparacion no confunde dominio con dimension.

PROYECCION
----------
Estandarizacion sobre TODAS las instancias y PCA a 2D. No es la proyeccion PILOT
de MATILDA, que optimiza la separacion segun desempeno de algoritmos; PCA es una
primera aproximacion honesta y hay que declararla como tal. La conclusion que se
reporta no es la posicion exacta sino si las nubes se solapan.

Uso:  ~/.venvs/la1/bin/python run_instance_space.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio.bbob import load_all as load_bbob_all
from la1.portfolio.batch import load_all as load_batch_all
from la1.portfolio.column import load_all as load_col_all
from la1.portfolio.flash import load_all as load_flash_all
from la1.portfolio.hen import load_all as load_hen_all
from la1.portfolio.reactor import load_all as load_cstr_all
from la1.portfolio.sthe import load_all as load_sthe_all
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
N_REPS = 3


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
        rows.append({"instance": inst.name, "domain": inst.domain, "d": inst.d,
                     "n": n, "rep": rep, **f})
    return rows


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    print(f"Features: {len(usable)}")

    # Casos base + variantes parametricas. IMPORTANTE: el conjunto de features
    # utilizables se determina en `run_portfolio.py` sobre los 19 casos BASE, no
    # sobre las 168 instancias. Seleccionar features con las variantes dentro
    # dejaria que casi-duplicados dominen el criterio de estabilidad.
    from la1.portfolio import batch, column, flash, hen, reactor, sthe
    process = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        process += mod.load_all()
        keep, dropped = mod.load_variants(8)
        process += keep
        if dropped:
            print(f"  {mod.__name__.split('.')[-1]}: {len(dropped)} variantes degeneradas descartadas")
    print(f"Instancias de proceso: {len(process)}")
    dims = tuple(sorted({i.d for i in process}))
    print(f"Dimensiones replicadas en BBOB: {dims}")
    bbob = load_bbob_all(dims)

    rows = []
    for inst in process + bbob:
        rows += features_of(inst)
        if inst.domain == "BBOB" and inst.name.endswith("f24_d%d" % inst.d):
            print(f"  BBOB d={inst.d} completo")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "instance_space_features.csv", index=False)

    # ---- Matriz de instancias: media sobre replicas
    M = df.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    X, cols = X[:, keep], [c for c, k in zip(usable, keep) if k]
    print(f"Features finitas en todas las instancias: {len(cols)}/{len(usable)}")

    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    PC = U[:, :2] * S[:2]
    var = (S ** 2 / (S ** 2).sum())[:2]
    M["PC1"], M["PC2"] = PC[:, 0], PC[:, 1]
    M[["instance", "domain", "d", "PC1", "PC2"]].to_csv(
        RESULTS / "instance_space_projection.csv", index=False)
    print(f"Varianza explicada: PC1 {var[0]:.1%}, PC2 {var[1]:.1%}")

    # ---- Separacion en el espacio COMPLETO (no solo en 2D)
    PROC_DOMAINS = ["STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH"]
    proc = Z[M["domain"].isin(PROC_DOMAINS).to_numpy()]
    synth = Z[(M["domain"] == "BBOB").to_numpy()]

    def med_pairwise(A, B):
        return float(np.median([np.linalg.norm(a - b) for a in A for b in B]))

    within_p = med_pairwise(proc, proc)
    within_s = med_pairwise(synth, synth)
    between = med_pairwise(proc, synth)

    # ¿el vecino mas cercano de cada instancia de proceso es sintetico o de proceso?
    nn_same = 0
    for i, z in enumerate(proc):
        dp = min(np.linalg.norm(z - o) for j, o in enumerate(proc) if j != i)
        ds = min(np.linalg.norm(z - o) for o in synth)
        nn_same += dp < ds
    frac_nn = nn_same / len(proc)

    print("\n=== Separacion en el espacio de features completo ===")
    print(f"  distancia mediana dentro de proceso : {within_p:.2f}")
    print(f"  distancia mediana dentro de BBOB    : {within_s:.2f}")
    print(f"  distancia mediana proceso <-> BBOB  : {between:.2f}")
    print(f"  razon entre/dentro(proceso)         : {between/within_p:.2f}")
    print(f"  instancias de proceso cuyo vecino mas cercano es de proceso: "
          f"{nn_same}/{len(proc)} = {frac_nn:.0%}")

    (RESULTS / "instance_space_summary.json").write_text(json.dumps({
        "n_process": int(len(proc)), "n_bbob": int(len(synth)),
        "features": cols, "explained_var_pc1_pc2": [float(v) for v in var],
        "median_within_process": within_p, "median_within_bbob": within_s,
        "median_between": between, "ratio_between_within": between / within_p,
        "frac_process_nn_is_process": frac_nn,
    }, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    style = {"BBOB": ("#bbbbbb", "o", 28, "BBOB (24 funciones)"),
             "STHE": ("#d95f02", "s", 90, "STHE (intercambiadores)"),
             "HEN": ("#2c7fb8", "^", 110, "HEN (redes de intercambio)"),
             "COLUMN": ("#7570b3", "D", 90, "Destilación (método corto)"),
             "REACTOR": ("#1b9e77", "P", 110, "CSTR no isotérmicos"),
             "FLASH": ("#e7298a", "v", 90, "Cascada de flashes"),
             "BATCH": ("#66a61e", "*", 150, "Reactor por lotes (perfil T)")}
    for dom, (c, m, s, lab) in style.items():
        sub = M[M["domain"] == dom]
        ax.scatter(sub["PC1"], sub["PC2"], c=c, marker=m, s=s, label=lab,
                   edgecolor="k" if dom != "BBOB" else "none", linewidth=0.5, alpha=0.9)
    for _, r in M[M["domain"] != "BBOB"].iterrows():
        ax.annotate(r["instance"].replace("STHE_", "").replace("HEN_", ""),
                    (r["PC1"], r["PC2"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(f"PC1 ({var[0]:.0%} de la varianza)")
    ax.set_ylabel(f"PC2 ({var[1]:.0%})")
    ax.set_title("Instance space: problemas de diseño de proceso frente a BBOB")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "instance_space.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "instance_space.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
