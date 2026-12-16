"""¿Las variantes parametricas son instancias nuevas o una instancia con ruido?

Criterio de muerte declarado antes de correr (piloto_resultados.md, decision del
2026-07-25): si las variantes de un mismo caso base se apelmazan —es decir, si su
dispersion es despreciable frente a la distancia entre casos base— entonces
generar variantes NO hace crecer el portafolio y el paper se queda en 6 problemas
independientes.

Se mide, en el espacio de las features utilizables estandarizadas:

    d_var    distancia mediana entre variantes del MISMO caso base
    d_case   distancia mediana entre casos base distintos
    d_bbob   distancia mediana entre funciones BBOB distintas (referencia externa)

Lectura:
    d_var / d_case  ~ 0     -> apelmazadas: no son instancias
    d_var / d_case  ~ 1     -> las variantes cubren tanto terreno como los casos
    d_var / d_bbob          -> las situa contra la dispersion de un benchmark real

Uso:  ~/.venvs/la1/bin/python run_variant_dispersion.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio.sthe import CASES, load_all, load_variants
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
N_PER_CASE = 8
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
        rows.append({"instance": inst.name, "rep": rep, **f})
    return rows


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    base = load_all()
    variants, dropped = load_variants(N_PER_CASE)
    if dropped:
        print(f'  descartadas por paisaje degenerado ({len(dropped)}): {dropped}')
    print(f"{len(base)} casos base + {len(variants)} variantes ({N_PER_CASE} por caso)")

    rows = []
    for inst in base + variants:
        rows += features_of(inst)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "variant_dispersion_features.csv", index=False)

    M = df.groupby("instance")[usable].mean()
    Z = ((M - M.mean()) / M.std().replace(0.0, np.nan)).dropna(axis=1)
    print(f"Features con varianza: {Z.shape[1]}/{len(usable)}")
    names = list(Z.index)
    A = Z.to_numpy(float)
    D = np.linalg.norm(A[:, None] - A[None, :], axis=2)

    def group_of(name: str) -> str:
        return name.replace("STHE_", "").split("_v")[0]

    groups = [group_of(n) for n in names]
    idx = {c: [i for i, g in enumerate(groups) if g == c] for c in CASES}

    within = [D[i, j] for c in CASES for i in idx[c] for j in idx[c] if i < j]
    between = [D[i, j] for a in CASES for b in CASES if a < b
               for i in idx[a] for j in idx[b]]
    d_var, d_case = float(np.median(within)), float(np.median(between))

    # referencia externa: dispersion entre funciones BBOB en d=12
    from la1.portfolio.bbob import load_bbob
    brows = []
    for fid in range(1, 25):
        brows += features_of(load_bbob(fid, 12), n_reps=1)
    B = pd.DataFrame(brows).groupby("instance")[usable].mean()
    Zb = ((B - M.mean()) / M.std().replace(0.0, np.nan))[Z.columns].to_numpy(float)
    Db = np.linalg.norm(Zb[:, None] - Zb[None, :], axis=2)
    d_bbob = float(np.median(Db[np.triu_indices_from(Db, k=1)]))

    print("\n=== DISPERSION ===")
    print(f"  d_var  (entre variantes del mismo caso) : {d_var:.3f}")
    print(f"  d_case (entre casos base distintos)     : {d_case:.3f}")
    print(f"  d_bbob (entre funciones BBOB, d=12)     : {d_bbob:.3f}")
    print(f"  d_var / d_case  = {d_var/d_case:.3f}")
    print(f"  d_var / d_bbob  = {d_var/d_bbob:.3f}")

    print("\n  por caso base:")
    per_case = {}
    for c in CASES:
        w = [D[i, j] for i in idx[c] for j in idx[c] if i < j]
        per_case[c] = float(np.median(w))
        print(f"    {c}: mediana entre sus variantes = {per_case[c]:.3f}  (n={len(idx[c])})")

    verdict = ("APELMAZADAS: las variantes no son instancias nuevas"
               if d_var / d_case < 0.25 else
               "DISPERSAS: las variantes cubren terreno propio")
    print(f"\n  VEREDICTO: {verdict}")

    (RESULTS / "variant_dispersion.json").write_text(json.dumps({
        "n_per_case": N_PER_CASE, "d_var": d_var, "d_case": d_case, "d_bbob": d_bbob,
        "ratio_var_case": d_var / d_case, "ratio_var_bbob": d_var / d_bbob,
        "per_case_median": per_case, "verdict": verdict,
    }, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    U, S, _ = np.linalg.svd(A - A.mean(0), full_matrices=False)
    PC = U[:, :2] * S[:2]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = dict(zip(CASES, ["#d95f02", "#2c7fb8", "#7570b3", "#1b9e77"]))
    for c in CASES:
        pts = PC[idx[c]]
        is_base = [not ("_v" in names[i]) for i in idx[c]]
        ax.scatter(pts[:, 0], pts[:, 1], c=colors[c], s=45, alpha=0.75, label=f"{c} + variantes")
        ax.scatter(pts[is_base, 0], pts[is_base, 1], facecolor="none",
                   edgecolor="k", s=180, linewidth=1.4)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Variantes paramétricas de STHE (círculo negro = caso base)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "variant_dispersion.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "variant_dispersion.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
