"""Cifras derivadas de los analisis de sensibilidad anadidos tras el analisis principal (2026-10-30).

MOTIVO
------
Los cinco analisis de sensibilidad (run_sens_tie_tolerance.py,
run_a2_posthoc.py, run_b1_restart_counts.py, run_pso_boundary.py,
run_cmaes_normalized.py) dejaron sus numeros en sus JSON. Los verificadores
independientes recalcularon a mano varias cifras que el manuscrito necesita y
que ningun artefacto guardaba: el p con familias como unidad y el p ajustado
por Holm bajo cada variante, el Wilcoxon de casos base bajo cada variante, la
incertidumbre por semillas de las cuotas que deciden un criterio, los lideres
por caso base y las fracciones exactas de liderazgo por familia. Este script
las calcula desde los CSV de corridas, sin volver a correr optimizadores, para
que toda cifra citada salga de un artefacto.

LECTURAS
--------
Cada lectura sustituye UN optimizador por su variante y deja los otros seis
como estan guardados:
  stored            las corridas principales (debe reproducir stats_v3.json)
  pso_reflect       PSO-reflect en proceso; BBOB guardado (lectura pre-declarada de D)
  pso_reflect_both  PSO-reflect en ambas suites (lectura adicional de D)
  cmaes_norm        CMA-ES-norm en proceso; BBOB guardado (lectura pre-declarada de E)
  cmaes_norm_both   CMA-ES-norm en ambas suites, solo si las 1080 x 30 existen
  cmaes_stds        CMA-ES-stds en STHE/COLUMN/FLASH/REACTOR; HEN y BATCH con las
                    corridas guardadas (CMA_stds = 1 alli; construccion de E)
  joint             PSO-reflect y CMA-ES-norm A LA VEZ en proceso; BBOB guardado
  joint_both        las dos variantes a la vez en ambas suites
Las dos lecturas conjuntas se anadieron el 2026-11-13 (revision previa al envio): las
lecturas de arriba sustituyen un optimizador cada vez y ninguna aplicaba las dos
variantes juntas. Son adicionales, sin criterio declarado de antemano.

RANGOS MEDIOS (anadido el 2026-11-13, revision previa al envio)
-----------------------------------------------------------
La tau declarada de antemano se calcula sobre cuotas de victoria, que solo
cuentan primeros lugares. Cada lectura reporta ademas la tau de Kendall sobre
RANGOS MEDIOS: rango de la mediana de cada optimizador dentro de cada instancia
(empates exactos promediados), promedio por cluster (caso base o funcion) y
media de clusters; tau sin random, numero de pares concordantes de 15 e IC
percentil por bootstrap de clusters (B = 2000, default_rng(20260801) fresco).
Lectura adicional, no declarada de antemano.

Tambien anadidos el 2026-11-13: el perfil de tolerancia de las corridas
principales (fraccion de instancias con la mediana dentro de eps relativo de la
mejor mediana) y el conteo de corridas que nunca hallaron un punto evaluable
(mejor valor igual a la barrera).

Para cada lectura: cuotas por suite, Welch por cluster de los siete
optimizadores (caso base vs funcion), Holm sobre los siete (random incluido con
p = 1, como en el manuscrito), Welch con familias como unidad para PSO y CMA-ES
(agrupamiento de run_family_sensitivity.py), tau sin random con IC por
bootstrap de clusters (RNG fresco default_rng(20260801), B = 2000, mismo codigo
que run_a13_stats.py), Wilcoxon PSO contra CMA-ES sobre la brecha relativa
mediana de los 19 casos base (f* = minimo del campo de la lectura en la
instancia; para stored reproduce a2_posthoc.json) con su test de signos, y el
conteo descriptivo de instancias en que PSO tiene menor mediana que CMA-ES.

Incertidumbre por semillas de una cuota: bootstrap de semillas al estilo A3 de
run_a13_stats.py (indice de semillas compartido por los siete optimizadores en
cada instancia), B = 2000, default_rng(20260801); se reporta la media, el
intervalo percentil 95 % y la fraccion de replicas por debajo del umbral del
criterio pre-declarado. Lectura adicional, no pre-declarada.

Liderazgo por familia (Figura 1b): lider por caso base y probabilidades
EXACTAS de liderazgo bajo re-muestreo de casos base dentro de la familia, por
enumeracion de los k^k sorteos ordenados (k = 3 o 4); reemplaza las fracciones
Monte Carlo de a2_posthoc.json, que solo tienen 10 (35) re-muestreos distintos.
Tambien la probabilidad de que al menos tres metodos distintos lideren alguna
familia con las familias re-muestreadas de forma independiente.

Otros: Holm sobre las seis pruebas no degeneradas (sin random); valores por
defecto de pycma 4.4.4 por dimension (popsize, maxiter, tolstagnation); brecha
por red de los esquemas de reinicio por nivel (definicion de run_b1_analysis.py);
resumen de reinicios a 16x desde b1_restart_counts.csv, incluido el conteo de
reinicios con al menos dos iteraciones.

Salida: results/v3/sensitivity_extras.json
Uso:    ~/.venvs/la1/bin/python run_sensitivity_extras.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from la1.stats import welch_t_clusters

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
B_TAU = 2000
B_SEEDS = 2000
SEED = 20260801
N_SEEDS = 30
FAM_PREFIX = {"HEN": "HEN", "STHE": "STHE", "COL": "COLUMN", "CSTR": "REACTOR",
              "FLASH": "FLASH", "BATCH": "BATCH"}
STDS_FAMS = {"STHE", "COLUMN", "FLASH", "REACTOR"}


def rd(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def family_of(instance: str) -> str:
    head = instance.split("_")[0]
    for pre, fam in FAM_PREFIX.items():
        if head.startswith(pre):
            return fam
    raise ValueError(instance)


def frac_wins(med: pd.DataFrame) -> pd.DataFrame:
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down con maximo acumulado (mismo codigo que verify_paper_numbers.py)."""
    order = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, p) in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p))
        out[k] = run
    return out


def kt(x, y) -> float:
    return float(sps.kendalltau(x, y).statistic)


# ---------------------------------------------------------------------------
# carga
# ---------------------------------------------------------------------------
pr = rd(V3 / "baselines_process_30seeds.csv")
pr = pr[~pr.instance.str.startswith("HENYG")][["instance", "optimizer", "seed", "best"]]
bb = rd(V3 / "baselines_bbob5_30seeds.csv")[["instance", "optimizer", "seed", "best"]]
assert pr.instance.nunique() == 164 and bb.instance.nunique() == 1080

refl = rd(V3 / "pso_reflect_30seeds.csv")
refl_p = refl[refl.domain != "BBOB"][["instance", "optimizer", "seed", "best"]]
refl_b = refl[refl.domain == "BBOB"][["instance", "optimizer", "seed", "best"]]

cn = rd(V3 / "cmaes_normalized_30seeds.csv")
proc_names = set(pr.instance)
bbob_names = set(bb.instance)


def full_rows(df: pd.DataFrame, opt: str, names: set[str]) -> pd.DataFrame:
    """Filas de `opt` en las instancias de `names` que tienen las 30 semillas."""
    d = df[(df.optimizer == opt) & df.instance.isin(names)]
    d = d.drop_duplicates(["instance", "seed"])
    n = d.groupby("instance").seed.nunique()
    keep = n.index[n == N_SEEDS]
    return d[d.instance.isin(keep)][["instance", "optimizer", "seed", "best"]]


norm_p = full_rows(cn, "CMA-ES-norm", proc_names)
norm_b = full_rows(cn, "CMA-ES-norm", bbob_names)
stds_p = full_rows(cn, "CMA-ES-stds", proc_names)
stds_p = stds_p[stds_p.instance.map(family_of).isin(STDS_FAMS)]
assert norm_p.instance.nunique() == 164, norm_p.instance.nunique()
assert refl_p.instance.nunique() == 164 and refl_b.instance.nunique() == 1080
assert stds_p.instance.nunique() == 110, stds_p.instance.nunique()


def substitute(base: pd.DataFrame, opt: str, new: pd.DataFrame) -> pd.DataFrame:
    """Sustituye las corridas de `opt` por las de la variante en sus instancias."""
    inst = set(new.instance)
    keep = base[~((base.optimizer == opt) & base.instance.isin(inst))]
    return pd.concat([keep, new.assign(optimizer=opt)], ignore_index=True)


READINGS = {
    "stored": (pr, bb, "corridas principales"),
    "pso_reflect": (substitute(pr, "PSO", refl_p), bb,
                    "PSO-reflect en proceso, BBOB guardado (pre-declarada, D)"),
    "pso_reflect_both": (substitute(pr, "PSO", refl_p), substitute(bb, "PSO", refl_b),
                         "PSO-reflect en ambas suites (adicional, D)"),
    "cmaes_norm": (substitute(pr, "CMA-ES", norm_p), bb,
                   "CMA-ES-norm en proceso, BBOB guardado (pre-declarada, E)"),
    "cmaes_stds": (substitute(pr, "CMA-ES", stds_p), bb,
                   "CMA-ES-stds en STHE/COLUMN/FLASH/REACTOR, HEN y BATCH guardados (adicional, E)"),
}
assert norm_b.instance.nunique() == 1080, "CMA-ES-norm incompleto en BBOB"
if norm_b.instance.nunique() == 1080:
    READINGS["cmaes_norm_both"] = (substitute(pr, "CMA-ES", norm_p),
                                   substitute(bb, "CMA-ES", norm_b),
                                   "CMA-ES-norm en ambas suites (adicional, E)")
_joint_p = substitute(substitute(pr, "PSO", refl_p), "CMA-ES", norm_p)
READINGS["joint"] = (_joint_p, bb,
                     "PSO-reflect y CMA-ES-norm a la vez en proceso, BBOB guardado "
                     "(adicional, 2026-11-13)")
READINGS["joint_both"] = (_joint_p,
                          substitute(substitute(bb, "PSO", refl_b), "CMA-ES", norm_b),
                          "PSO-reflect y CMA-ES-norm a la vez en ambas suites "
                          "(adicional, 2026-11-13)")


# ---------------------------------------------------------------------------
# una lectura
# ---------------------------------------------------------------------------
def medians(df: pd.DataFrame) -> pd.DataFrame:
    m = df.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    assert m.notna().all().all()
    return m


def tau_ci(Wp: pd.DataFrame, Wb: pd.DataFrame, clus_p, clus_b) -> list[float]:
    rng = np.random.default_rng(SEED)              # RNG fresco por lectura
    mask = np.array([o != "random" for o in OPTS])
    pc, bc = np.array(sorted(set(clus_p))), np.array(sorted(set(clus_b)))
    taus = np.empty(B_TAU)
    for i in range(B_TAU):
        cp = rng.choice(pc, len(pc)); cb = rng.choice(bc, len(bc))
        wpb = pd.concat([Wp[clus_p == c] for c in cp])
        wbb = pd.concat([Wb[clus_b == c] for c in cb])
        sp = wpb.mean().reindex(OPTS).to_numpy()[mask]
        sb = wbb.mean().reindex(OPTS).to_numpy()[mask]
        taus[i] = kt(sp, sb)
    return [float(np.quantile(taus, q)) for q in (0.025, 0.975)]


def mean_rank_block(med_p: pd.DataFrame, med_b: pd.DataFrame) -> dict:
    """tau de Kendall sobre rangos medios por cluster (lectura adicional)."""
    nr = [o for o in OPTS if o != "random"]
    Rp, Rb = med_p.rank(axis=1), med_b.rank(axis=1)
    clus_p = Rp.index.str.split("_v").str[0]
    clus_b = Rb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    Gp, Gb = Rp.groupby(clus_p).mean(), Rb.groupby(clus_b).mean()
    rp, rb = Gp.mean(), Gb.mean()
    t = kt(rp[nr], rb[nr])
    pairs = list(itertools.combinations(nr, 2))
    conc = [f"{a} vs {b}" for a, b in pairs if (rp[a] - rp[b]) * (rb[a] - rb[b]) > 0]
    disc = [f"{a} vs {b}" for a, b in pairs if (rp[a] - rp[b]) * (rb[a] - rb[b]) < 0]
    rng = np.random.default_rng(SEED)              # RNG fresco por lectura
    pc, bc = Gp.index.to_numpy(), Gb.index.to_numpy()
    taus = np.array([kt(Gp.loc[rng.choice(pc, len(pc))].mean()[nr],
                        Gb.loc[rng.choice(bc, len(bc))].mean()[nr])
                     for _ in range(B_TAU)])
    return {"mean_rank_process": {o: float(rp[o]) for o in OPTS},
            "mean_rank_bbob": {o: float(rb[o]) for o in OPTS},
            "order_process": list(rp[nr].sort_values().index),
            "order_bbob": list(rb[nr].sort_values().index),
            "tau_no_random": t, "n_pairs": len(pairs),
            "n_concordant": len(conc), "n_discordant": len(disc),
            "discordant_pairs": disc,
            "tau_ci95_cluster_bootstrap": [float(np.quantile(taus, q))
                                           for q in (0.025, 0.975)],
            "frac_bootstrap_tau_le_0": float(np.mean(taus <= 0)),
            "tau_band": ("inversion" if t <= 0 else
                         "weak transfer" if t < 0.6 else "partial transfer")}


def tolerance_profile(med: pd.DataFrame) -> dict:
    """Fraccion de instancias con la mediana dentro de eps relativo de la mejor."""
    mn = med.min(axis=1)
    gap = med.sub(mn, axis=0).div(np.maximum(mn.abs(), 1e-12), axis=0)
    return {f"{e:g}": {o: float((gap[o] <= e).mean()) for o in OPTS}
            for e in (1e-9, 1e-3, 1e-2, 1e-1)}


def runs_without_evaluable_point() -> dict:
    """Corridas cuyo mejor valor es la barrera: nunca vieron un punto con objetivo."""
    fail = pr[pr.best >= 1e11]
    med = pr.groupby(["instance", "optimizer"]).best.median().unstack()
    by_inst = fail.groupby(["instance", "optimizer"]).size()
    return {"n_runs": int(len(fail)), "n_total": int(len(pr)),
            "by_optimizer": {k: int(v) for k, v in fail.groupby("optimizer").size().items()},
            "by_family": {k: int(v) for k, v in
                          fail.groupby(fail.instance.map(family_of)).size().items()},
            "by_instance_optimizer": {f"{i}|{o}": int(v) for (i, o), v in by_inst.items()},
            "instances_all_seeds_failed": sorted(f"{i}|{o}" for (i, o), v in by_inst.items()
                                                 if v == N_SEEDS),
            "instances_median_at_barrier": {o: int((med[o] >= 1e11).sum()) for o in OPTS},
            "bbob_n_runs": int((bb.best >= 1e11).sum())}


def gap_wilcoxon(df_p: pd.DataFrame) -> dict:
    base = sorted(i for i in df_p.instance.unique() if "_v" not in i)
    d = df_p[df_p.instance.isin(base)]
    fstar = d.groupby("instance").best.min()
    g = d.assign(gap=(d.best - d.instance.map(fstar)) / d.instance.map(fstar).abs())
    gm = g.groupby(["instance", "optimizer"]).gap.median().unstack()
    diff = gm["PSO"] - gm["CMA-ES"]
    w = sps.wilcoxon(gm["PSO"], gm["CMA-ES"])
    n_pso, n_cma = int((diff < 0).sum()), int((diff > 0).sum())
    return {"n_base": len(base), "W": float(w.statistic), "p": float(w.pvalue),
            "n_zero": int((diff == 0).sum()),
            "n_pso_lower_gap": n_pso, "n_cmaes_lower_gap": n_cma,
            "sign_test_p": float(sps.binomtest(n_pso, n_pso + n_cma, 0.5).pvalue)}


def reading(df_p: pd.DataFrame, df_b: pd.DataFrame, label: str) -> dict:
    med_p, med_b = medians(df_p), medians(df_b)
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)
    clus_p = Wp.index.str.split("_v").str[0]
    clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    fam_p = pd.Index([family_of(i) for i in Wp.index])
    out = {"label": label,
           "share_process": {o: float(Wp[o].mean()) for o in OPTS},
           "share_bbob": {o: float(Wb[o].mean()) for o in OPTS},
           "welch": {}, "welch_family_unit": {}}
    for o in OPTS:
        pp = pd.Series(Wp[o].values, index=clus_p).groupby(level=0).mean().values
        pb = pd.Series(Wb[o].values, index=clus_b).groupby(level=0).mean().values
        w = welch_t_clusters(pp, pb)
        p = w["p"] if np.isfinite(w["p"]) else 1.0      # random: varianza nula
        se = w["diff"] / w["t"] if np.isfinite(w["t"]) and w["t"] != 0 else np.nan
        tc = sps.t.ppf(0.975, w["df"]) if np.isfinite(w["df"]) else np.nan
        out["welch"][o] = {"diff": float(w["diff"]), "t": float(w["t"]),
                           "df": float(w["df"]), "p": float(p),
                           "ci95": ([float(w["diff"] - tc * se), float(w["diff"] + tc * se)]
                                    if np.isfinite(se) else None)}
    hp = holm({o: out["welch"][o]["p"] for o in OPTS})
    for o in OPTS:
        out["welch"][o]["p_holm7"] = hp[o]
    for o in ("PSO", "CMA-ES"):
        fp = Wp[o].groupby(fam_p).mean().to_numpy()
        fb = pd.Series(Wb[o].values, index=clus_b).groupby(level=0).mean().to_numpy()
        w = welch_t_clusters(fp, fb)
        out["welch_family_unit"][o] = {"n_clusters": [len(fp), len(fb)],
                                       "diff": float(w["diff"]), "p": float(w["p"])}
    mask = np.array([o != "random" for o in OPTS])
    sp = np.array([Wp[o].mean() for o in OPTS]); sb = np.array([Wb[o].mean() for o in OPTS])
    t_nr = kt(sp[mask], sb[mask])
    out["tau_no_random"] = t_nr
    out["tau_with_random"] = kt(sp, sb)
    out["tau_ci95_no_random_fresh_rng"] = tau_ci(Wp, Wb, clus_p, clus_b)
    out["tau_band"] = ("inversion" if t_nr <= 0 else
                       "weak transfer" if t_nr < 0.6 else "partial transfer")
    out["pso_median_below_cmaes"] = int((med_p["PSO"] < med_p["CMA-ES"]).sum())
    out["wilcoxon_gap_pso_cmaes_base"] = gap_wilcoxon(df_p)
    ranks = med_p[~med_p.index.str.contains("_v")].rank(axis=1)
    out["friedman_mean_ranks_base"] = {o: float(ranks[o].mean()) for o in OPTS}
    out["mean_rank"] = mean_rank_block(med_p, med_b)
    fam_share = Wp.groupby(fam_p).mean()
    out["share_process_by_family"] = {f: {o: float(fam_share.loc[f, o]) for o in OPTS}
                                      for f in fam_share.index}
    return out


def seed_bootstrap_share(df_p: pd.DataFrame) -> dict:
    """Distribucion por semillas de la cuota de proceso (estilo A3)."""
    rng = np.random.default_rng(SEED)
    insts = sorted(df_p.instance.unique())
    tot = np.zeros((B_SEEDS, len(OPTS)))
    for i in insts:
        A = (df_p[df_p.instance == i]
             .pivot_table(index="seed", columns="optimizer", values="best")[OPTS].values)
        idx = rng.integers(0, A.shape[0], (B_SEEDS, A.shape[0]))
        wm = np.median(A[idx], axis=1)
        mn = wm.min(axis=1, keepdims=True)
        tol = 1e-9 * np.maximum(1.0, np.abs(mn))
        Wt = (wm - mn <= tol).astype(float)
        Wt /= Wt.sum(axis=1, keepdims=True)
        tot += Wt
    sh = tot / len(insts)
    return {o: {"mean": float(sh[:, k].mean()),
                "ci95": [float(np.quantile(sh[:, k], 0.025)),
                         float(np.quantile(sh[:, k], 0.975))],
                "_draws": sh[:, k]} for k, o in enumerate(OPTS)}


# ---------------------------------------------------------------------------
# liderazgo por familia (Figura 1b), exacto
# ---------------------------------------------------------------------------
def leadership() -> dict:
    fstar = pr.groupby("instance").best.min()
    g = pr.assign(gap=(pr.best - pr.instance.map(fstar)) /
                  pr.instance.map(fstar).abs().clip(lower=1e-12),
                  fam=pr.instance.map(family_of),
                  case=pr.instance.str.split("_v").str[0])
    point = g.groupby(["fam", "optimizer"]).gap.median().unstack()[OPTS]
    S = json.loads((V3 / "stats_v3.json").read_text())
    for f in point.index:                           # regresion vs Figura 1b
        for o in OPTS:
            assert round(point.loc[f, o], 4) == S["a2_family_gaps"][o][f], (f, o)
    by_case = g.groupby(["case", "optimizer"]).gap.median().unstack()[OPTS]
    case_leader = by_case.idxmin(axis=1)
    out = {"point_leader": point.idxmin(axis=1).to_dict(),
           "base_case_leader": case_leader.to_dict(),
           "base_case_median_gap": json.loads(by_case.to_json()),
           "exact_leader_prob": {}, "n_ordered_draws": {}}
    gaps = {c: {o: g[(g.case == c) & (g.optimizer == o)].gap.to_numpy() for o in OPTS}
            for c in by_case.index}
    for f in sorted(point.index):
        cases = sorted(c for c in by_case.index if family_of(c) == f)
        k = len(cases)
        cnt: dict[str, int] = {}
        for draw in itertools.product(cases, repeat=k):
            m = {o: np.median(np.concatenate([gaps[c][o] for c in draw])) for o in OPTS}
            mn = min(m.values())
            tol = 1e-9 * max(1.0, abs(mn))
            lead = [o for o in OPTS if m[o] - mn <= tol]
            assert len(lead) == 1, (f, draw, lead)
            cnt[lead[0]] = cnt.get(lead[0], 0) + 1
        out["n_ordered_draws"][f] = k ** k
        out["exact_leader_prob"][f] = {o: c / k ** k for o, c in sorted(cnt.items())}
    # P(al menos tres lideres distintos), familias independientes
    fams = sorted(out["exact_leader_prob"])
    dists = [list(out["exact_leader_prob"][f].items()) for f in fams]
    p3 = 0.0
    for combo in itertools.product(*dists):
        pr_ = float(np.prod([p for _, p in combo]))
        if len({o for o, _ in combo}) >= 3:
            p3 += pr_
    out["prob_at_least_three_leaders"] = p3
    return out


# ---------------------------------------------------------------------------
# reinicios: brecha por red y resumen de conteos
# ---------------------------------------------------------------------------
def restarts() -> dict:
    df = rd(V3 / "b1_sweep.csv")
    best_v3 = rd(V3 / "baselines_process_30seeds.csv").groupby("instance").best.min()
    bk = df.groupby(["instance", "level"]).best.min().rename("bk").reset_index()
    bk["bk"] = bk.apply(lambda r: min(r.bk, best_v3.get(r.instance, np.inf))
                        if r.level == 1 else r.bk, axis=1)
    df = df.merge(bk, on=["instance", "level"])
    df["gap"] = (df.best - df.bk) / df.bk.abs().clip(lower=1e-12)
    gm = df.groupby(["instance", "level", "optimizer"]).gap.median().unstack()
    nets = ("HEN_2H2C", "HEN_3H3C", "HEN_5H5C")
    out = {"hen_gap_by_network": {
        n: {str(lv): {o: float(gm.loc[(n, lv), o]) for o in gm.columns}
            for lv in (1, 4, 16)} for n in nets}}
    rc = rd(V3 / "b1_restart_counts.csv")
    assert rc.reproduces_bitwise.all()

    def n_substantive(row) -> int:
        it = [int(x) for x in str(row.iters_per_run).split(";")]
        return sum(1 for x in it[1:] if x >= 2)

    rc["n_restarts_ge2_iter"] = rc.apply(n_substantive, axis=1)
    cells = {}
    for (inst, lv, opt), d in rc.groupby(["instance", "level", "optimizer"]):
        cells[f"{inst}|L{lv}|{opt}"] = {
            "n_seeds": int(len(d)),
            "restarts_median": float(d.n_restarts.median()),
            "restarts_min": int(d.n_restarts.min()), "restarts_max": int(d.n_restarts.max()),
            "restarts_ge2_iter_median": float(d.n_restarts_ge2_iter.median()),
            "n_seeds_with_restart": int((d.n_restarts > 0).sum()),
            "n_seeds_improved_after_first_run": int(d.improved_after_first_run.sum()),
            "n_seeds_small_regime": int(d.any_small_regime.sum())}
    out["cells"] = cells
    l16 = {k.split("|")[0]: v for k, v in cells.items() if "|L16|IPOP" in k}
    out["l16_ipop_cases_instrumented"] = len(l16)
    out["l16_ipop_cases_median_ge1"] = sorted(c for c, v in l16.items()
                                              if v["restarts_median"] >= 1)
    out["l16_ipop_cases_median0"] = sorted(c for c, v in l16.items()
                                           if v["restarts_median"] == 0)
    hen_big = rc[rc.instance.isin(["HEN_3H3C", "HEN_5H5C"])]
    out["hen_big_runs"] = int(len(hen_big))
    out["hen5_runs_with_restart"] = int((rc[rc.instance == "HEN_5H5C"].n_restarts > 0).sum())
    out["hen5_runs"] = int((rc.instance == "HEN_5H5C").sum())
    h3 = rc[(rc.instance == "HEN_3H3C") & (rc.level == 16)]
    out["hen3_l16"] = {
        "seeds_with_restart_per_variant": {o: int((d.n_restarts > 0).sum())
                                           for o, d in h3.groupby("optimizer")},
        "max_frac_budget_restarts": float(h3.frac_budget_restarts.max()),
        "seeds_improved_after_first_run": int(h3.improved_after_first_run.sum())}
    pairs = rc.pivot_table(index=["instance", "level", "seed"], columns="optimizer",
                           values=["best", "popsizes", "any_small_regime"], aggfunc="first")
    same = ((pairs["best"]["IPOP"] == pairs["best"]["BIPOP"]) &
            (pairs["popsizes"]["IPOP"] == pairs["popsizes"]["BIPOP"]))
    small = pairs["any_small_regime"]["BIPOP"].astype(bool)
    out["ipop_bipop_pairs"] = {"n": int(len(pairs)),
                               "no_small_run": int((~small).sum()),
                               "no_small_run_identical": int((same & ~small).sum()),
                               "small_run": int(small.sum())}
    return out


def bbob_optimum_location() -> dict:
    """Donde esta el optimo de las 1080 instancias BBOB, respecto a la caja [-5,5]^d."""
    import ioh
    per_f = {}
    for f in range(1, 25):
        mx, on_bound, n = 0.0, 0, 0
        for d in (4, 5, 6, 8, 10, 12, 20, 27, 75):
            for i in range(1, 6):
                x = np.abs(np.asarray(ioh.get_problem(f, i, d, ioh.ProblemClass.BBOB).optimum.x))
                mx = max(mx, float(x.max()))
                on_bound += int(np.isclose(x, 5.0).sum())
                n += d
        per_f[f"f{f:02d}"] = {"max_abs_xopt": mx, "frac_coords_on_bound": on_bound / n}
    inside = [k for k, v in per_f.items() if v["max_abs_xopt"] <= 4.0]
    return {"per_function": per_f, "functions_with_xopt_in_[-4,4]": len(inside),
            "functions_with_coords_on_bound": sorted(k for k, v in per_f.items()
                                                     if v["frac_coords_on_bound"] > 0)}


def posthoc_wilcoxon_holm() -> dict:
    """Post-hoc alternativo: Wilcoxon por pares sobre la brecha mediana de los
    19 casos base, Holm sobre los 21 pares (comprueba que el conjunto de pares
    que difieren depende del procedimiento). Lectura adicional."""
    base = sorted(i for i in pr.instance.unique() if "_v" not in i)
    d = pr[pr.instance.isin(base)]
    fstar = d.groupby("instance").best.min()
    g = d.assign(gap=(d.best - d.instance.map(fstar)) / d.instance.map(fstar).abs())
    gm = g.groupby(["instance", "optimizer"]).gap.median().unstack()[OPTS]
    ps = {f"{a} vs {b}": float(sps.wilcoxon(gm[a], gm[b]).pvalue)
          for a, b in itertools.combinations(OPTS, 2)}
    hp = holm(ps)
    return {"p": ps, "p_holm": hp,
            "pairs_holm_below_0.05": sorted(k for k, v in hp.items() if v < 0.05),
            "n_pairs_holm_below_0.05": int(sum(v < 0.05 for v in hp.values())),
            "pso_vs_cmaes_p_holm": hp["PSO vs CMA-ES"]}


def boundary_summary() -> dict:
    """Lectura de D sin circularidad: quien encontro cada mejor conocido.

    10 de los 19 mejores conocidos los encontro PSO con proyeccion, que coloca
    coordenadas exactamente en la cota; su fraccion en cota no es independiente
    de la regla. Los encontrados por CMA-ES (que no aterriza en la cota) se
    resumen a 1e-9 y a 1e-3 del ancho. Lectura adicional, no pre-declarada.
    """
    P = json.loads((V3 / "pso_boundary.json").read_text())
    bk = P["part_a"]["best_known_point"]["per_base_case"]
    gap = P["part_b"]["per_base_case_gap"]["per_case"]
    rows = pd.DataFrame({c: {"found_by": v["found_by"], "f9": v["frac_bound"],
                             "f3": v["frac_bound_extra"]["0.001"],
                             "gap": gap[c]["median_paired_gap"],
                             "holm": gap[c]["sign_test_seeds_p_holm19"],
                             "better": gap[c]["seeds_reflect_better"],
                             "worse": gap[c]["seeds_reflect_worse"]}
                         for c, v in bk.items()}).T
    for c in ("f9", "f3", "gap", "holm"):
        rows[c] = rows[c].astype(float)
    rows["d"] = [int(bk[c]["d"]) for c in rows.index]
    by = {}
    for who, d in rows.groupby("found_by"):
        n9 = int(sum(round(f * k) for f, k in zip(d.f9, d.d)))
        n3 = int(sum(round(f * k) for f, k in zip(d.f3, d.d)))
        by[who] = {"n": int(len(d)), "cases": sorted(d.index),
                   "n_coords": int(d.d.sum()),
                   "n_coords_on_bound_1e-9": n9, "n_coords_within_1e-3": n3,
                   "mean_frac_bound_1e-9": float(d.f9.mean()),
                   "mean_frac_bound_1e-3": float(d.f3.mean())}
    rho9 = sps.spearmanr(rows.f9, rows.gap)
    rho3 = sps.spearmanr(rows.f3, rows.gap)
    sig = rows[rows.holm < 0.05]
    return {"best_known_by_finder": by,
            # ninguna de las dos correlaciones estaba en el diseno de run_pso_boundary.py
            "spearman_bound_frac_vs_gap": {
                "additional_tol_1e-9": {"rho": float(rho9.statistic), "p": float(rho9.pvalue)},
                "additional_tol_1e-3": {"rho": float(rho3.statistic), "p": float(rho3.pvalue)}},
            "holm_significant_reflect_worse": sorted(sig.index[sig.worse > sig.better]),
            "holm_significant_reflect_better": sorted(sig.index[sig.better > sig.worse]),
            "bbob_face_fraction_clip_eval": P["additional_not_predeclared"]["bbob_face_fraction"]["clip_eval"],
            "best_point_frac_1e-3_by_family": P["part_a"]["additional_not_predeclared"]
            ["looser_tolerances"]["0.001"]}


def pycma_defaults() -> dict:
    """Valores que pycma usa en ejecucion (popsize real 4 + 3 ln N en las expresiones)."""
    import cma
    out = {"cma_version": cma.__version__}
    for d in (8, 27, 75):
        es = cma.CMAEvolutionStrategy(d * [0.5], 0.25, {"verbose": -9, "seed": 1})
        out[str(d)] = {"popsize": int(es.popsize), "maxiter": int(es.opts["maxiter"]),
                       "tolstagnation": int(es.opts["tolstagnation"])}
    return out


def main() -> None:
    S = json.loads((V3 / "stats_v3.json").read_text())
    A2 = json.loads((V3 / "a2_posthoc.json").read_text())
    out = {"date": "2026-11-13", "script": "run_sensitivity_extras.py",
           "role": "cifras derivadas de los analisis de sensibilidad; lecturas adicionales "
                   "salvo donde se indica que reproducen una lectura pre-declarada",
           "rng": f"default_rng({SEED}) fresco en cada bootstrap", "readings": {}}
    for name, (dp, dbb, label) in READINGS.items():
        out["readings"][name] = reading(dp, dbb, label)
        r = out["readings"][name]
        print(f"{name:17s} PSO {r['share_process']['PSO']:.4f} CMA {r['share_process']['CMA-ES']:.4f} "
              f"| PSO p {r['welch']['PSO']['p']:.3g} Holm {r['welch']['PSO']['p_holm7']:.3g} "
              f"fam {r['welch_family_unit']['PSO']['p']:.3g} | tau {r['tau_no_random']:+.3f} "
              f"{r['tau_ci95_no_random_fresh_rng']} | Wx p {r['wilcoxon_gap_pso_cmaes_base']['p']:.3f}")

    # regresion: la lectura stored reproduce stats_v3 y a2_posthoc
    st = out["readings"]["stored"]
    for o in OPTS:
        assert st["share_process"][o] == S["a1"][o]["proc_frac"], o
        assert st["share_bbob"][o] == S["a1"][o]["bbob_frac"], o
    assert st["welch"]["PSO"]["p"] == S["a1"]["PSO"]["welch"]["p"]
    assert st["tau_no_random"] == S["a2_tau"]["tau_no_random"]
    wx = A2["ii_wilcoxon_gap_pso_cmaes"]
    assert st["wilcoxon_gap_pso_cmaes_base"]["W"] == wx["stat"]
    assert st["wilcoxon_gap_pso_cmaes_base"]["p"] == wx["p"]
    out["regression"] = "PASS: stored reproduce stats_v3.a1, a2_tau y a2_posthoc.ii"

    # cuanto mueve cada variante la cuota del optimizador que sustituye, por suite
    R_ = out["readings"]
    shift = {"PSO reflect": {"process": R_["pso_reflect_both"]["share_process"]["PSO"] - st["share_process"]["PSO"],
                             "bbob": R_["pso_reflect_both"]["share_bbob"]["PSO"] - st["share_bbob"]["PSO"]}}
    if "cmaes_norm_both" in R_:
        shift["CMA-ES unit scale"] = {
            "process": R_["cmaes_norm_both"]["share_process"]["CMA-ES"] - st["share_process"]["CMA-ES"],
            "bbob": R_["cmaes_norm_both"]["share_bbob"]["CMA-ES"] - st["share_bbob"]["CMA-ES"]}
    out["share_shift_by_variant"] = shift
    out["max_abs_bbob_share_shift"] = max(abs(v["bbob"]) for v in shift.values())
    out["min_abs_process_share_shift"] = min(abs(v["process"]) for v in shift.values())
    # lectura conjunta: cuanto se mueve cada cuota, por suite (ambas variantes en ambas)
    jb = R_["joint_both"]
    out["share_shift_joint"] = {
        o: {"process": jb["share_process"][o] - st["share_process"][o],
            "bbob": jb["share_bbob"][o] - st["share_bbob"][o]} for o in ("PSO", "CMA-ES")}
    out["max_abs_bbob_share_shift_incl_joint"] = max(
        out["max_abs_bbob_share_shift"],
        max(abs(v["bbob"]) for v in out["share_shift_joint"].values()))
    out["tolerance_profile_stored"] = {"process": tolerance_profile(medians(pr)),
                                       "bbob": tolerance_profile(medians(bb))}
    out["runs_without_evaluable_point"] = runs_without_evaluable_point()

    holm6 = holm({o: st["welch"][o]["p"] for o in OPTS if o != "random"})
    out["holm6_without_random_stored"] = holm6

    sb = {}
    for name, thr, opt, side in (("stored", None, "PSO", None),
                                 ("pso_reflect", 0.20, "PSO", "below"),
                                 ("cmaes_norm", 0.50, "CMA-ES", "below")):
        dp = READINGS[name][0]
        dist = seed_bootstrap_share(dp)
        e = {o: {k: v for k, v in dist[o].items() if k != "_draws"} for o in ("PSO", "CMA-ES")}
        if thr is not None:
            e["criterion_threshold"] = thr
            e["criterion_optimizer"] = opt
            e["frac_draws_below_threshold"] = float((dist[opt]["_draws"] < thr).mean())
        sb[name] = e
    out["seed_bootstrap_share_process"] = sb
    out["leadership"] = leadership()
    out["restarts"] = restarts()
    out["pycma_defaults"] = pycma_defaults()
    out["bbob_optimum_location"] = bbob_optimum_location()
    out["boundary"] = boundary_summary()
    out["posthoc_wilcoxon_holm"] = posthoc_wilcoxon_holm()
    PB = json.loads((V3 / "pso_boundary.json").read_text())
    BOX = json.loads((V3 / "cmaes_normalized.json").read_text())["box_geometry_base_cases"]
    ratios = {k: v["width_ratio_max_min"] for k, v in BOX.items()}
    out["process_geometry"] = {
        "best_known_bound_frac_all19": PB["part_a"]["best_known_point"]["frac_bound_all19"],
        "best_known_bound_frac_by_family": PB["part_a"]["best_known_point"]["frac_bound_by_family"],
        "width_ratio_max_min_by_case": ratios,
        "width_ratio_max_min_overall": max(ratios.values())}

    (V3 / "sensitivity_extras.json").write_text(json.dumps(out, indent=2))
    print("-> results/v3/sensitivity_extras.json")


if __name__ == "__main__":
    main()
