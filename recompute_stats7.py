"""Regenera TODOS los estadisticos del paper con el campo de 7 optimizadores.

Las fracciones de victoria son relativas al campo: agregar SA y GA puede mover
cada numero del paper aunque las filas de los 5 originales no cambien. Este
script recalcula todo lo que §4.1, §4.3, el control HENYG y la Fig. 3 citan,
y lo deja en results/stats7.json para editar el manuscrito desde un solo lugar.

Uso:  ~/.venvs/la1/bin/python recompute_stats7.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
RUGGED = {"f16", "f21", "f23"}
N_TESTS = 7          # correccion de Bonferroni sobre los 7 tests por optimizador

out: dict = {}

proc = pd.read_csv(RESULTS / "baselines.csv")
bb = pd.read_csv(RESULTS / "baselines_bbob.csv")
assert sorted(proc.optimizer.unique()) == sorted(OPTS), proc.optimizer.unique()


def winners(df):
    return df.groupby(["instance", "optimizer"])["best"].median().unstack().idxmin(axis=1)


wp, wb = winners(proc), winners(bb)
base = wp[~wp.index.str.contains("_v")]

# ---- 1. fracciones de victoria + Fisher/OR, suite completa y casos base ----
print(f"{'opt':11s} {'proc %':>7s} {'BBOB %':>7s} {'OR':>7s} {'p':>10s} "
      f"{'p*7':>10s}   base: {'n/19':>5s} {'OR':>6s} {'p':>10s} {'p*7':>10s}")
tab = {}
for o in OPTS:
    a, c = int((wp == o).sum()), int((wb == o).sum())
    orr, p = fisher_exact([[a, len(wp) - a], [c, len(wb) - c]])
    ab = int((base == o).sum())
    orb, pb = fisher_exact([[ab, len(base) - ab], [c, len(wb) - c]])
    tab[o] = {"proc_wins": a, "proc_frac": a / len(wp), "bbob_wins": c,
              "bbob_frac": c / len(wb), "or_full": orr, "p_full": p,
              "p_full_bonf": min(1.0, p * N_TESTS), "base_wins": ab,
              "or_base": orb, "p_base": pb,
              "p_base_bonf": min(1.0, pb * N_TESTS)}
    print(f"{o:11s} {a/len(wp):7.1%} {c/len(wb):7.1%} {orr:7.2f} {p:10.1e} "
          f"{min(1,p*N_TESTS):10.1e}        {ab:2d}/19 {orb:6.2f} {pb:10.1e} "
          f"{min(1,pb*N_TESTS):10.1e}")
out["win_table"] = tab
out["n_proc"], out["n_bbob"] = int(len(wp)), int(len(wb))

# ---- 2. rangos medios ------------------------------------------------------
mr = (proc.groupby(["instance", "optimizer"])["best"].median().unstack()
      .rank(axis=1).mean().sort_values())
out["mean_rank_proc"] = json.loads(mr.round(3).to_json())
print("\nrango medio (proceso):", dict(mr.round(2)))

# ---- 3. head-to-head PSO vs CMA-ES (no depende del campo) ------------------
m = proc.groupby(["instance", "optimizer"])["best"].median().unstack()
out["pso_beats_cmaes"] = int((m["PSO"] < m["CMA-ES"]).sum())
print(f"head-to-head: PSO < CMA-ES en {out['pso_beats_cmaes']}/{len(m)}")

# ---- 4. test de region rugosa con ganadores nuevos -------------------------
usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                            index_col=0).query("usable").index)
fe = pd.read_csv(RESULTS / "instance_space_features.csv")
M = fe.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
X = M[usable].to_numpy(float)
keep = np.isfinite(X).all(axis=0)
X = X[:, keep]
Z = (X - X.mean(0)) / X.std(0)
D = np.linalg.norm(Z[:, None] - Z[None, :], axis=2)
isb = M.domain.eq("BBOB").to_numpy()
names = M.instance.to_numpy()
bidx = np.where(isb)[0]
nn = {names[i]: re.search(r"(f\d+)", names[bidx[np.argmin(D[i, bidx])]]).group(1)
      for i in np.where(~isb)[0]}
rug = [i for i in wp.index if nn.get(i) in RUGGED]
oth = [i for i in wp.index if nn.get(i) not in RUGGED]
a = int((wp[rug] == "PSO").sum())
c = int((wp[oth] == "PSO").sum())
orr, p = fisher_exact([[a, len(rug) - a], [c, len(oth) - c]])
out["rugged"] = {"pso_rugged": a, "n_rugged": len(rug), "pso_other": c,
                 "n_other": len(oth), "or": orr, "p": p}
print(f"rugosas: PSO {a}/{len(rug)}  resto {c}/{len(oth)}  OR={orr:.1f} p={p:.1e}")

# ---- 5. HENYG con 7 metodos ------------------------------------------------
hy = pd.read_csv(RESULTS / "henyg_baselines.csv")
hmed = hy.groupby(["instance", "optimizer"])["best"].median().unstack()
hgap = hmed.sub(hmed.min(axis=1), axis=0).div(
    hmed.min(axis=1).abs().clip(lower=1e-12), axis=0)
out["henyg_winners"] = hmed.idxmin(axis=1).to_dict()
out["henyg_gaps"] = json.loads(hgap.round(4).to_json())
print("\nHENYG ganadores:", out["henyg_winners"])
print(hgap.round(3).to_string())

# ---- 6. silueta por ganador (etiquetas nuevas) -----------------------------
pr = pd.read_csv(RESULTS / "instance_space_projection.csv")
pr = pr[pr.domain != "BBOB"]
lab = wp.reindex(pr.instance).to_numpy()
out["silhouette_pca2d"] = float(silhouette_score(pr[["PC1", "PC2"]], lab))
Mp = fe[fe.domain != "BBOB"].groupby("instance")[usable].mean().dropna(axis=1)
Zp = ((Mp - Mp.mean()) / Mp.std()).dropna(axis=1)
lab2 = wp.reindex(Zp.index).to_numpy()
out["silhouette_full"] = float(silhouette_score(Zp.to_numpy(), lab2))
Y = pd.get_dummies(pd.Series(lab2)).to_numpy(float)
pls = PLSRegression(n_components=2).fit(Zp.to_numpy(), Y)
out["silhouette_pls2d"] = float(silhouette_score(pls.x_scores_, lab2))
print(f"\nsiluetas: PCA2D={out['silhouette_pca2d']:.3f} "
      f"PLS2D={out['silhouette_pls2d']:.3f} full={out['silhouette_full']:.3f}")

# ---- 7. brechas por familia (para el texto; fig3 las recalcula sola) -------
bk = proc.groupby("instance")["best"].min()
proc2 = proc.assign(gap=(proc.best - proc.instance.map(bk))
                    / proc.instance.map(bk).abs().clip(lower=1e-12))
fam = proc2.groupby(["domain", "optimizer"])["gap"].median().unstack()[OPTS]
out["family_gaps"] = json.loads(fam.round(4).to_json())
print("\nbrechas por familia:")
print(fam.round(3).to_string())

n_fam_winners = fam.idxmin(axis=1).nunique()
out["n_family_winners"] = int(n_fam_winners)
print(f"\nfamilias ganadas por {n_fam_winners} metodos distintos: "
      f"{dict(fam.idxmin(axis=1))}")

(RESULTS / "stats7.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nresults/stats7.json escrito")
