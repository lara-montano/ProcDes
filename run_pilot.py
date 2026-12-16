"""Proyeccion supervisada del instance space (aproximacion a PILOT).

QUE ES Y QUE NO ES
------------------
PILOT (Munoz et al., metodologia de MATILDA) busca una proyeccion lineal del
espacio de features que maximice la correlacion entre la posicion en el plano y
el desempeno de los algoritmos, de modo que regiones del mapa se correspondan con
regiones donde un algoritmo gana. Aqui se usa **PLS de dos componentes** entre
features y desempeno, que persigue el mismo objetivo por una via distinta y mas
simple.

**Hay que declararlo asi en el manuscrito:** es una proyeccion supervisada
equivalente en proposito, no la implementacion canonica de PILOT. La version
canonica esta disponible en el toolkit de MATILDA y queda como trabajo futuro.

Para que la proyeccion sea honesta, el desempeno debe conocerse tambien en las
instancias BBOB, no solo en las de proceso: si se ajustara solo con proceso, el
mapa estaria optimizado para separar lo que ya sabemos y las funciones sinteticas
entrarian como pasajeras. Por eso este script corre primero los cinco
optimizadores sobre las 216 instancias BBOB.

Uso:  ~/.venvs/la1/bin/python run_pilot.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from la1.portfolio.bbob import load_bbob
from run_baselines import N_SEEDS, OPTIMIZERS, budget_for

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
BBOB_BASELINES = RESULTS / "baselines_bbob.csv"


def bbob_baselines(dims: tuple[int, ...]) -> pd.DataFrame:
    if BBOB_BASELINES.exists():
        print(f"baselines BBOB ya calculados: {BBOB_BASELINES.name}")
        return pd.read_csv(BBOB_BASELINES)

    rows, t0 = [], time.time()
    todo = [(fid, d) for d in dims for fid in range(1, 25)]
    for k, (fid, d) in enumerate(todo, 1):
        inst = load_bbob(fid, d)
        b = budget_for(d)
        for oname, fn in OPTIMIZERS.items():
            for seed in range(N_SEEDS):
                rows.append({"instance": inst.name, "domain": "BBOB", "d": d,
                             "budget": b, "optimizer": oname, "seed": seed,
                             "best": fn(inst, b, seed)})
        if k % 24 == 0:
            print(f"  [{k}/{len(todo)}] {(time.time()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(BBOB_BASELINES, index=False)
    return df


def performance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Brecha relativa mediana por (instancia, optimizador), en log1p."""
    med = df.groupby(["instance", "optimizer"])["best"].median().unstack()
    best = med.min(axis=1)
    gap = med.sub(best, axis=0).div(best.abs().clip(lower=1e-12), axis=0)
    return np.log1p(gap.clip(lower=0))


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    feats = pd.read_csv(RESULTS / "instance_space_features.csv")
    F = feats.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    dims = tuple(sorted(F.loc[F.domain != "BBOB", "d"].unique()))

    proc = pd.read_csv(RESULTS / "baselines.csv")
    bb = bbob_baselines(dims)
    perf = performance_matrix(pd.concat([proc, bb], ignore_index=True))

    common = [i for i in F.instance if i in perf.index]
    F = F[F.instance.isin(common)].set_index("instance").loc[common].reset_index()
    P = perf.loc[common]
    print(f"instancias con features y desempeno: {len(common)}")

    X = F[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    X, cols = X[:, keep], [c for c, k in zip(usable, keep) if k]
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    Y = P.to_numpy(float)
    Y = (Y - Y.mean(0)) / np.where(Y.std(0) > 0, Y.std(0), 1.0)

    from sklearn.cross_decomposition import PLSRegression

    pls = PLSRegression(n_components=2, scale=False).fit(Z, Y)
    PC = pls.transform(Z)

    # PCA para comparar
    U, S, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    PCA2 = U[:, :2] * S[:2]

    F["PILOT1"], F["PILOT2"] = PC[:, 0], PC[:, 1]
    F["PCA1"], F["PCA2"] = PCA2[:, 0], PCA2[:, 1]
    F[["instance", "domain", "d", "PILOT1", "PILOT2", "PCA1", "PCA2"]].to_csv(
        RESULTS / "pilot_projection.csv", index=False)

    # ---- ¿separa mejor por algoritmo ganador?
    winner = P.idxmin(axis=1).loc[F.instance].to_numpy()
    def silhouette(coords):
        from sklearn.metrics import silhouette_score
        return float(silhouette_score(coords, winner))

    s_pilot, s_pca = silhouette(PC), silhouette(PCA2)
    corr = float(np.mean([abs(np.corrcoef(PC[:, 0], Y[:, j])[0, 1]) for j in range(Y.shape[1])]))
    corr_pca = float(np.mean([abs(np.corrcoef(PCA2[:, 0], Y[:, j])[0, 1]) for j in range(Y.shape[1])]))

    print("\n=== Proyeccion supervisada (PLS) vs PCA ===")
    print(f"  silueta por algoritmo ganador  PLS={s_pilot:.3f}   PCA={s_pca:.3f}")
    print(f"  |corr| media de la 1a componente con el desempeno  PLS={corr:.3f}   PCA={corr_pca:.3f}")
    print("\n  ganadores por region (PLS):")
    print(pd.crosstab(F.domain, winner).to_string())

    (RESULTS / "pilot_summary.json").write_text(json.dumps({
        "n_instances": len(common), "features": cols,
        "silhouette_pls": s_pilot, "silhouette_pca": s_pca,
        "mean_abs_corr_pls": corr, "mean_abs_corr_pca": corr_pca,
    }, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"BBOB": ("#cccccc", "o", 22), "STHE": ("#d95f02", "s", 55),
             "HEN": ("#2c7fb8", "^", 65), "COLUMN": ("#7570b3", "D", 55),
             "REACTOR": ("#1b9e77", "P", 65), "FLASH": ("#e7298a", "v", 55),
             "BATCH": ("#66a61e", "*", 90)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (a, b_, lab) in zip(axes, [("PCA1", "PCA2", f"PCA (silueta {s_pca:.2f})"),
                                       ("PILOT1", "PILOT2", f"PLS supervisada (silueta {s_pilot:.2f})")]):
        for dom, (c, m, s) in style.items():
            sub = F[F.domain == dom]
            ax.scatter(sub[a], sub[b_], c=c, marker=m, s=s, label=dom,
                       edgecolor="k" if dom != "BBOB" else "none", linewidth=0.4, alpha=0.85)
        ax.set_title(lab)
        ax.set_xlabel(a)
        ax.set_ylabel(b_)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Instance space: proyección no supervisada frente a supervisada por desempeño")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "pilot_projection.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "pilot_projection.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
