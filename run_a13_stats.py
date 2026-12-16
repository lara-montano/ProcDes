"""A1-A3 — Estadistica sobre los datos v3 (30 semillas, BBOB i1-i5).

REVISION DE AUDITORIA (2026-08-01): la version anterior determinaba el ganador
con `idxmin`, que ante EMPATES de mediana acredita al primero en el orden de
columnas — un criterio silencioso y dependiente del orden (36/1080 instancias
BBOB y 4/168 de proceso empatan; el bug del contador original: tolerancia
multiplicativa que se invierte con medianas negativas, frecuentes en BBOB).
Regla explicita desde esta version: empate si |med - min| <= 1e-9*max(1,|min|);
credito fraccional 1/k entre los k empatados. Los conteos "estrictos" (rugged,
head-to-head) usan solo ganadores unicos y excluyen empatadas, declarandolo.

Produce `results/v3/stats_v3.json`, el unico artefacto de numeros citables de
la fase de endurecimiento (regla §0.1.1). Politica de multiplicidad (§0.1.2):
el UNICO contraste confirmatorio de este script es el de PSO en A1; todo lo
demas se etiqueta exploratorio o descriptivo, y asi debe reportarse.

A1 (por optimizador): Welch t sobre proporciones de victoria POR CLUSTER
    (caso base / funcion BBOB) — el procedimiento calibrado por A5 v4
    (FPR 0.046-0.062 en 9 celdas con los tamanos de cluster de la suite;
    results/v3/a5_null_control_v4b.json).
    Verificacion: permutacion studentizada. Descriptivos: proporciones
    agrupadas, Fisher (el del paper original, degradado), bootstrap de
    clusters.
A2 (exploratorio): tau de Kendall entre suites con y sin random (bandas de
    redaccion pre-declaradas sobre la version SIN random), IC por bootstrap
    de clusters; Friedman + Wilcoxon-Holm sobre los 19 casos base; brechas
    relativas medianas por familia.
A3: el ganador como variable aleatoria — bootstrap sobre las 30 semillas,
    fracciones de victoria esperadas; compuerta pre-declarada: si alguna
    fraccion titular se desplaza >5 pp respecto del conteo determinista,
    subir a 50 semillas.
Extra: regresion vs congelado (semillas 0-9) y asociacion region rugosa
    (conjunto identico al congelado, b3_gate.json).

Uso:  ~/.venvs/la1/bin/python run_a13_stats.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from la1.stats import (cluster_bootstrap_diff, studentized_permutation,
                       welch_t_clusters)

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
B_TAU = 2000
B_SEEDS = 2000
RNG = np.random.default_rng(20260801)

out: dict = {"date": "2026-07-31", "n_seeds": 30,
             "confirmatory": "A1 PSO (Welch por cluster); resto exploratorio"}

# ---------- carga ----------
pr_all = pd.read_csv(V3 / "baselines_process_30seeds.csv")
henyg = pr_all[pr_all.instance.str.startswith("HENYG")]
pr = pr_all[~pr_all.instance.str.startswith("HENYG")]
bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv")
assert pr.instance.nunique() == 164 and bb.instance.nunique() == 1080

med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]


def frac_wins(med):
    """Matriz instancia x optimizador con credito 1/k ante empates."""
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


Wp, Wb = frac_wins(med_p), frac_wins(med_b)
win_p, win_b = med_p.idxmin(axis=1), med_b.idxmin(axis=1)   # solo para etiquetas
clus_p = Wp.index.str.split("_v").str[0]
clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
out["ties"] = {"process": int((Wp.max(axis=1) < 1.0).sum()),
               "bbob": int((Wb.max(axis=1) < 1.0).sum()),
               "rule": "1/k fraccional, tol 1e-9*max(1,|min|)"}
out["n_proc"], out["n_bbob"] = len(win_p), len(win_b)
out["n_clusters"] = [int(clus_p.nunique()), int(clus_b.nunique())]

# ---------- A1 ----------
print(f"{'opt':11s} {'proc%':>6s} {'bbob%':>6s} {'d_clu':>7s} "
      f"{'Welch p':>9s} {'stud p':>9s} {'IC boot 95%':>18s}")
a1 = {}
for o in OPTS:
    wp = pd.Series(Wp[o].values, index=clus_p)
    wb = pd.Series(Wb[o].values, index=clus_b)
    pp = wp.groupby(level=0).mean().values      # proporcion por cluster
    pb = wb.groupby(level=0).mean().values
    wgt = welch_t_clusters(pp, pb)
    stu = studentized_permutation(pp, pb, n_perm=10_000, rng=RNG)
    cw, cn = wp.groupby(level=0).sum().values, wp.groupby(level=0).count().values
    bw, bn = wb.groupby(level=0).sum().values, wb.groupby(level=0).count().values
    boo = cluster_bootstrap_diff(cw, cn, bw, bn, n_boot=10_000, rng=RNG)
    ftab = [[int(round(Wp[o].sum())), int(round((1 - Wp[o]).sum()))],
            [int(round(Wb[o].sum())), int(round((1 - Wb[o]).sum()))]]
    orr, pfis = sps.fisher_exact(ftab)
    a1[o] = {"proc_frac": float(Wp[o].mean()),
             "bbob_frac": float(Wb[o].mean()),
             "diff_cluster_means": wgt["diff"],
             "welch": wgt, "stud_perm": stu,
             "boot_ci_descr": [boo["lo"], boo["hi"]],
             "fisher_descr": {"or": float(orr), "p": float(pfis)},
             "role": "CONFIRMATORIO" if o == "PSO" else "exploratorio"}
    print(f"{o:11s} {a1[o]['proc_frac']:6.1%} {a1[o]['bbob_frac']:6.1%} "
          f"{wgt['diff']:+7.3f} {wgt['p']:9.2e} {stu['p']:9.2e} "
          f"[{boo['lo']:+.3f},{boo['hi']:+.3f}]")
out["a1"] = a1

# ---------- A2 ----------
shares_p = np.array([Wp[o].mean() for o in OPTS])
shares_b = np.array([Wb[o].mean() for o in OPTS])


def tau(x, y):
    return float(sps.kendalltau(x, y).statistic)


mask_nr = np.array([o != "random" for o in OPTS])
t_all, t_nr = tau(shares_p, shares_b), tau(shares_p[mask_nr], shares_b[mask_nr])

# IC por bootstrap de clusters (re-muestrear casos base y funciones)
pc, bc = np.array(sorted(set(clus_p))), np.array(sorted(set(clus_b)))
taus = np.empty(B_TAU)
for i in range(B_TAU):
    cp = RNG.choice(pc, len(pc)); cb = RNG.choice(bc, len(bc))
    wpb = pd.concat([Wp[clus_p == c] for c in cp])
    wbb = pd.concat([Wb[clus_b == c] for c in cb])
    sp = wpb.mean().reindex(OPTS).to_numpy()[mask_nr]
    sb = wbb.mean().reindex(OPTS).to_numpy()[mask_nr]
    taus[i] = tau(sp, sb)
ci_nr = [float(np.quantile(taus, q)) for q in (0.025, 0.975)]
band = ("inversion" if t_nr <= 0 else
        "weak transfer" if t_nr < 0.6 else "partial transfer")
out["a2_tau"] = {"tau_with_random": t_all, "tau_no_random": t_nr,
                 "ci95_no_random": ci_nr, "predeclared_band": band}
print(f"\nA2 tau: con random {t_all:+.3f}; SIN random {t_nr:+.3f} "
      f"IC[{ci_nr[0]:+.3f},{ci_nr[1]:+.3f}] -> banda '{band}'")

base_idx = ~win_p.index.str.contains("_v")
ranks = med_p[base_idx].rank(axis=1)
fr = sps.friedmanchisquare(*[ranks[o] for o in OPTS])
wx = sps.wilcoxon(med_p.loc[base_idx, "PSO"], med_p.loc[base_idx, "CMA-ES"])
out["a2_friedman_base"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue),
                           "mean_ranks": {o: float(ranks[o].mean()) for o in OPTS}}
out["a2_wilcoxon_pso_cmaes_base"] = {"stat": float(wx.statistic),
                                     "p": float(wx.pvalue)}
print(f"Friedman (19 base): chi2={fr.statistic:.1f} p={fr.pvalue:.2e}; "
      f"Wilcoxon PSO-CMAES p={wx.pvalue:.3f}")

fam = pr.instance.str.split("_").str[0].replace(
    {"COL": "COLUMN", "CSTR": "REACTOR"})
bk = pr.groupby("instance").best.min()
gaps = pr.assign(fam=fam.values,
                 gap=(pr.best - pr.instance.map(bk)) /
                     pr.instance.map(bk).abs().clip(lower=1e-12))
out["a2_family_gaps"] = json.loads(
    gaps.groupby(["fam", "optimizer"]).gap.median().unstack()[OPTS]
        .round(4).to_json())

# ---------- A3 ----------
def winner_bootstrap(df, meds):
    insts = meds.index
    exp_share = np.zeros(len(OPTS))
    arr = {i: df[df.instance == i].pivot_table(index="seed",
           columns="optimizer", values="best")[OPTS].values for i in insts}
    for i in insts:
        A = arr[i]                                    # 30 x 7
        idx = RNG.integers(0, A.shape[0], (B_SEEDS, A.shape[0]))
        wm = np.median(A[idx], axis=1)                # B x 7
        mn = wm.min(axis=1, keepdims=True)
        tol = 1e-9 * np.maximum(1.0, np.abs(mn))
        Wt = (wm - mn <= tol).astype(float)
        Wt /= Wt.sum(axis=1, keepdims=True)
        exp_share += Wt.mean(axis=0)
    return exp_share / len(insts)


e_p = winner_bootstrap(pr, med_p)
e_b = winner_bootstrap(bb, med_b)
shift = max(float(np.max(np.abs(e_p - shares_p))),
            float(np.max(np.abs(e_b - shares_b))))
out["a3"] = {"expected_share_proc": dict(zip(OPTS, e_p.round(4))),
             "expected_share_bbob": dict(zip(OPTS, e_b.round(4))),
             "max_shift_pp": round(100 * shift, 2),
             "gate_5pp": "PASS" if shift <= 0.05 else "FAIL -> 50 semillas"}
print(f"\nA3 desplazamiento maximo bootstrap-vs-determinista: "
      f"{100*shift:.2f} pp -> {out['a3']['gate_5pp']}")

# ---------- extras ----------
rug = set(json.loads((V3 / "b3_gate.json").read_text())["rugged_set"])
strict = Wp.max(axis=1) >= 1.0            # sin empate
isr = Wp.index.isin(rug) & strict
oth = ~Wp.index.isin(rug) & strict
a = int((win_p[isr] == "PSO").sum()); b_ = int((win_p[oth] == "PSO").sum())
orr, prug = sps.fisher_exact([[a, int(isr.sum()) - a],
                              [b_, int(oth.sum()) - b_]])
out["rugged_exploratory"] = {"pso_rugged": a, "n_rugged": int(isr.sum()),
                             "pso_other": b_, "n_other": int(oth.sum()),
                             "ties_excluded": int((~strict).sum()),
                             "or": float(orr), "p": float(prug)}
# composicion del conjunto rugoso y ganadores fuera de HEN (el conjunto rugoso no
# coincide exactamente con la familia HEN)
rug_all = [n for n in Wp.index if n in rug]
out["rugged_exploratory"]["n_rugged_all"] = len(rug_all)
out["rugged_exploratory"]["n_rugged_hen"] = sum(n.startswith("HEN_") for n in rug_all)
out["rugged_exploratory"]["winners_outside_hen"] = {
    n: str(win_p[n]) for n in rug_all if not n.startswith("HEN_")}
# ---- siluetas por ganador (Limitations). Integradas al pipeline en E1:
# antes vivian en un script suelto y un re-run las borro del artefacto.
usable = sorted(pd.read_csv(HERE / "results" / "features" /
                            "portfolio_usable.csv", index_col=0)
                .query("usable").index)
fe = pd.read_csv(HERE / "results" / "instance_space_features.csv")
pj = pd.read_csv(HERE / "results" / "instance_space_projection.csv")
pj = pj[pj.domain != "BBOB"]
lab = win_p.reindex(pj.instance).to_numpy()
Mp = fe[fe.domain != "BBOB"].groupby("instance")[usable].mean().dropna(axis=1)
Zp = ((Mp - Mp.mean()) / Mp.std()).dropna(axis=1)
lab2 = win_p.reindex(Zp.index).to_numpy()
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import silhouette_score
Y = pd.get_dummies(pd.Series(lab2)).to_numpy(float)
pls = PLSRegression(n_components=2).fit(Zp.to_numpy(), Y)
out["silhouettes_v3"] = {
    "pca2d": round(float(silhouette_score(pj[["PC1", "PC2"]], lab)), 3),
    "pls2d": round(float(silhouette_score(pls.x_scores_, lab2)), 3),
    "full": round(float(silhouette_score(Zp.to_numpy(), lab2)), 3)}
print("siluetas:", out["silhouettes_v3"])

out["henyg_winners"] = henyg.groupby(["instance", "optimizer"]).best.median() \
    .unstack()[OPTS].idxmin(axis=1).to_dict()
out["pso_beats_cmaes"] = int((med_p["PSO"] < med_p["CMA-ES"]).sum())

(V3 / "stats_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nHENYG: {out['henyg_winners']}")
print(f"head-to-head PSO<CMA-ES: {out['pso_beats_cmaes']}/{len(med_p)}")
print("results/v3/stats_v3.json escrito")
