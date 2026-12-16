"""A2 (puntos 2 y 3 de plan_v3 §A2) — post-hoc de Friedman, Wilcoxon sin
escala, IC de las brechas por familia, e IC de Welch + Holm de A1.

Proposito. Cierra cuatro observaciones de arbitraje: (1) el post-hoc de
Friedman con Holm pre-declarado en plan_v3 §A2.2 nunca se reporto; (2) el
Wilcoxon PSO vs CMA-ES de stats_v3.json usa medianas CRUDAS, cuya escala
cambia entre casos base (la magnitud de |d| la fija la unidad de cada
objetivo); (3) las brechas por familia (§A2.3) no llevan IC; (4) el IC de
Welch y los p de Holm de A1 solo se calculan dentro de
verify_paper_numbers.py. Todo es sobre datos precomputados: no se ejecuta
ningun optimizador. Exploratorio (§0.1.2) salvo (iv), que solo re-expresa
el contraste confirmatorio ya existente.

CRITERIOS PRE-DECLARADOS (copiados de la tarea; no se cambian tras ver
resultados):

(i) Friedman post-hoc on the 19 base cases with the SAME ranks as
    run_a13_stats.py (ranks of raw medians within each base case): all 21
    pairwise z tests on mean ranks, z = (R_i - R_j)/sqrt(k(k+1)/(6N)) with
    k=7, N=19, two-sided, Holm-adjusted over the 21 pairs (Demsar 2006;
    Derrac et al. 2011). Also the Nemenyi critical difference at alpha=0.05
    for reference. Report adjusted p for every pair and specifically PSO vs
    CMA-ES.
(ii) Wilcoxon signed-rank PSO vs CMA-ES on the 19 base cases using a
    scale-free metric: the median over seeds of the relative gap
    (best - f*)/|f*| with f* the lowest value recorded on that instance by
    any optimizer and seed in the main runs (the gap definition of Figure
    1b). Two-sided; report statistic, exact p (scipy default for n=19
    without zeros), number of zero differences, and the raw-median version
    currently in stats_v3.json for comparison. Pre-declared: the gap version
    is the valid test and replaces the raw one in the text.
(iii) Family-gap intervals: replicate a2_family_gaps of stats_v3.json
    exactly (median relative gap per family and optimizer over instances and
    seeds), then two 95% percentile bootstrap intervals (B=2000,
    default_rng(20261030)): (a) resampling seeds within each instance;
    (b) resampling base-case clusters within each family (whole base case
    with its variants). Also, per family, the fraction of cluster-bootstrap
    replicates in which each optimizer has the lowest median gap (leader
    stability).
(iv) For the seven A1 contrasts in stats_v3.json: the 95% Welch confidence
    interval of the difference and the Holm-adjusted p over the seven,
    computed with la1/stats.py internals or the same formula
    verify_paper_numbers.py uses; they must reproduce [0.12, 0.48] for PSO
    and adjusted p 0.014 (PSO), 0.064 (GA), 0.19 (CMA-ES).

DECISIONES DE IMPLEMENTACION (fijadas ANTES de correr; completan lo que el
criterio no especifica):
- Datos: baselines_process_30seeds.csv sin los 3 HENYG (no son miembros de
  la suite) y baselines_bbob5_30seeds.csv, leidos con
  float_precision='round_trip'. stats_v3.json se genero con el parser por
  defecto de pandas; se reporta la sensibilidad al parser (seccion
  "parser_sensitivity") para que la replicacion no dependa de eso.
- f* (mejor conocido) y la brecha: identicos a run_a13_stats.py y a
  make_fig3_v3.py: bk = min por instancia sobre optimizadores y semillas;
  gap = (best - bk)/|bk|.clip(lower=1e-12). En los bootstraps f* queda FIJO
  en su valor de los datos completos (es la referencia de normalizacion, no
  un estimando).
- Familia: prefijo del nombre de instancia, COL->COLUMN y CSTR->REACTOR
  (como run_a13_stats.py). Caso base (cluster) = nombre antes de "_v".
- (i) Holm: escalonado con monotonia (maximo acumulado), tope 1, la misma
  formula que verify_paper_numbers.py. Nemenyi: q_0.05 =
  studentized_range.ppf(0.95, k, inf)/sqrt(2) (2.949 en la tabla de Demsar);
  CD = q * sqrt(k(k+1)/(6N)).
- (ii) scipy.stats.wilcoxon con sus valores por defecto (zero_method
  'wilcox', method 'auto' = exacto para n <= 50). Si hubiera diferencias
  nulas scipy cambia a la aproximacion normal: se reporta tal cual y, como
  LECTURA ADICIONAL etiquetada, el exacto sobre las diferencias no nulas.
- (iii-a) Bootstrap de semillas: por instancia se re-muestrean los 30
  indices de semilla con reemplazo, el MISMO vector de indices para los 7
  optimizadores (como winner_bootstrap de A3), independiente entre
  instancias; la mediana se toma sobre todas las filas (instancia, semilla)
  de la familia.
- (iii-b) Bootstrap de clusters: por familia se sortean, con reemplazo,
  tantos casos base como tiene la familia (3; STHE 4); se juntan todas sus
  filas (con multiplicidad) y se toma la mediana por optimizador.
- Un solo generador default_rng(20261030), consumido en este orden: (a)
  familias en orden alfabetico, en bloques de 250 replicas; despues (b)
  familias en orden alfabetico, replica por replica.
- Lider: optimizador con la menor brecha mediana; empates con la regla del
  proyecto (|g - min| <= 1e-9*max(1,|min|)) y credito 1/k. Se reporta cuantas
  replicas tuvieron empate. La estabilidad del lider en el bootstrap de
  semillas se agrega como LECTURA ADICIONAL (el criterio solo la pide para
  clusters).
- (iv) Se recalculan las proporciones por cluster igual que run_a13_stats.py
  y se pasa por welch_t_clusters; IC = diff -/+ t_{0.975,df} * denom con
  denom de la1.stats._welch_parts (equivale a diff/t de verify_paper_numbers.py
  cuando t != 0). Para random (varianza 0 en ambas suites, df indefinido) el
  IC es degenerado y se reporta null. Holm sobre los 7 p (random p=1).

Uso:  ~/.venvs/la1/bin/python run_a2_posthoc.py
Salida: results/v3/a2_posthoc.json
"""
from __future__ import annotations

# Un hilo BLAS ANTES de importar numpy (incidente 2026-07-31; ver
# run_v3_baselines.py). Aqui no hay optimizadores, pero se mantiene la regla.
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("PYTHONHASHSEED", "12345")

import itertools
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from la1.stats import _welch_parts, welch_t_clusters

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
B = 2000
SEED = 20261030
CHUNK = 250
ALPHA = 0.05
T0 = time.time()

S = json.loads((V3 / "stats_v3.json").read_text())
out: dict = {"date": "2026-10-30", "script": "run_a2_posthoc.py",
             "role": ("exploratorio (plan_v3 §A2.2-A2.3, §0.1.2); (iv) "
                      "re-expresa el confirmatorio A1 PSO sin cambiarlo"),
             "inputs": ["results/v3/baselines_process_30seeds.csv",
                        "results/v3/baselines_bbob5_30seeds.csv",
                        "results/v3/stats_v3.json"],
             "B": B, "rng": f"default_rng({SEED})"}


def _nan2none(x):
    """JSON estricto: NaN/inf -> null."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def df_full(df: pd.DataFrame) -> dict:
    """DataFrame -> {fila: {columna: float}} a precision completa (to_json
    redondea a 10 decimales y borraria brechas de orden 1e-7)."""
    return {str(i): {str(c): float(df.loc[i, c]) for c in df.columns}
            for i in df.index}


def holm(pvals: dict) -> dict:
    """Holm escalonado con maximo acumulado y tope 1 (como
    verify_paper_numbers.py)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, adj = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def family_of(names: pd.Series) -> pd.Series:
    return names.str.split("_").str[0].replace({"COL": "COLUMN",
                                               "CSTR": "REACTOR"})


# ---------- carga ----------
def load(fp: str | None):
    kw = {} if fp is None else {"float_precision": fp}
    pa = pd.read_csv(V3 / "baselines_process_30seeds.csv", **kw)
    p = pa[~pa.instance.str.startswith("HENYG")].copy()
    assert p.instance.nunique() == 164
    return p


pr = load("round_trip")
bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv", float_precision="round_trip")
assert bb.instance.nunique() == 1080
assert (pr.groupby(["instance", "optimizer"]).size() == 30).all()

med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
base_idx = ~med_p.index.str.contains("_v")
assert base_idx.sum() == 19
bk = pr.groupby("instance").best.min()                  # f* por instancia
pr["gap"] = (pr.best - pr.instance.map(bk)) / \
    pr.instance.map(bk).abs().clip(lower=1e-12)
pr["fam"] = family_of(pr.instance).values
pr["clus"] = pr.instance.str.split("_v").str[0].values
out["data"] = {"n_process_instances": 164, "n_base_cases": 19,
               "min_abs_fstar": float(bk.abs().min()),
               "clip_1e-12_active": bool((bk.abs() < 1e-12).any())}

# ==========================================================================
# (i) Post-hoc de Friedman (Demsar 2006; Derrac et al. 2011)
# ==========================================================================
ranks = med_p[base_idx].rank(axis=1)                   # = run_a13_stats.py
fr = sps.friedmanchisquare(*[ranks[o] for o in OPTS])
R = ranks.mean()
k, N = len(OPTS), int(base_idx.sum())
se = math.sqrt(k * (k + 1) / (6.0 * N))
pairs, praw = {}, {}
for a, b in itertools.combinations(OPTS, 2):
    z = (R[a] - R[b]) / se
    p = float(2.0 * sps.norm.sf(abs(z)))
    key = f"{a} vs {b}"
    pairs[key] = {"rank_diff": float(R[a] - R[b]), "z": float(z), "p": p}
    praw[key] = p
padj = holm(praw)
for key in pairs:
    pairs[key]["p_holm"] = padj[key]
q05 = float(sps.studentized_range.ppf(1 - ALPHA, k, np.inf) / math.sqrt(2.0))
cd = q05 * se
sig_holm = sorted(k_ for k_, v in pairs.items() if v["p_holm"] < ALPHA)
over_cd = sorted(k_ for k_, v in pairs.items() if abs(v["rank_diff"]) > cd)
st_fr = S["a2_friedman_base"]
rep_fr = {"chi2_equal": float(fr.statistic) == st_fr["chi2"],
          "p_equal": float(fr.pvalue) == st_fr["p"],
          "mean_ranks_max_abs_diff": float(max(abs(R[o] - st_fr["mean_ranks"][o])
                                               for o in OPTS))}
out["i_friedman_posthoc"] = {
    "k": k, "N": N, "se_rank_diff": se,
    "friedman": {"chi2": float(fr.statistic), "p": float(fr.pvalue)},
    "mean_ranks": {o: float(R[o]) for o in OPTS},
    "ranks_by_base_case": df_full(ranks),
    "pairs": pairs,
    "pso_vs_cmaes": pairs["PSO vs CMA-ES"],
    "n_pairs": len(pairs),
    "pairs_holm_below_0.05": sig_holm,
    "nemenyi": {"alpha": ALPHA, "q_alpha": q05, "cd": cd,
                "pairs_rank_diff_above_cd": over_cd},
    "replication_vs_stats_v3": rep_fr}
print(f"(i) Friedman chi2={fr.statistic:.3f} p={fr.pvalue:.3e}; "
      f"se={se:.4f}; Nemenyi q={q05:.4f} CD={cd:.4f}")
for key, v in sorted(pairs.items(), key=lambda kv: kv[1]["p"]):
    print(f"    {key:24s} dR={v['rank_diff']:+.3f} z={v['z']:+.3f} "
          f"p={v['p']:.3e} p_holm={v['p_holm']:.3e}")
print(f"    replicacion: {rep_fr}")

# ==========================================================================
# (ii) Wilcoxon PSO vs CMA-ES sobre la brecha relativa (sin escala)
# ==========================================================================
gmed = pr.groupby(["instance", "optimizer"]).gap.median().unstack()[OPTS]
gb = gmed[base_idx]
d = (gb["PSO"] - gb["CMA-ES"]).to_numpy()
n_zero = int(np.sum(d == 0))
absd = np.abs(d[d != 0])
n_abs_ties = int(len(absd) - len(np.unique(absd)))
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    wx = sps.wilcoxon(gb["PSO"], gb["CMA-ES"])
method_used = ("approx (scipy cambio por ceros)"
               if any("zeros" in str(w_.message) for w_ in wlist) else
               "exact" if len(d) <= 50 else "approx")
wx_raw = sps.wilcoxon(med_p.loc[base_idx, "PSO"], med_p.loc[base_idx, "CMA-ES"])
st_wx = S["a2_wilcoxon_pso_cmaes_base"]
d_raw = (med_p.loc[base_idx, "PSO"] - med_p.loc[base_idx, "CMA-ES"]).to_numpy()
ii = {"metric": "mediana sobre 30 semillas de (best - f*)/|f*|, f* = minimo "
                "por instancia en las corridas principales (Figura 1c)",
      "n": int(len(d)), "n_zero_differences": n_zero,
      "n_tied_abs_differences": n_abs_ties,
      "stat": float(wx.statistic), "p": float(wx.pvalue),
      "method": method_used, "alternative": "two-sided",
      "n_pso_lower_gap": int(np.sum(d < 0)),
      "n_cmaes_lower_gap": int(np.sum(d > 0)),
      "gap_medians_base": {i: {"PSO": float(gb.loc[i, "PSO"]),
                               "CMA-ES": float(gb.loc[i, "CMA-ES"])}
                           for i in gb.index},
      "raw_version_stats_v3": st_wx,
      "raw_version_recomputed": {"stat": float(wx_raw.statistic),
                                 "p": float(wx_raw.pvalue),
                                 "n_zero_differences": int(np.sum(d_raw == 0)),
                                 "equal_to_stats_v3":
                                     float(wx_raw.statistic) == st_wx["stat"] and
                                     float(wx_raw.pvalue) == st_wx["p"]},
      "predeclared": "la version por brecha es la valida y reemplaza a la "
                     "cruda en el texto"}
if n_zero > 0:
    nz = d[d != 0]
    ex = sps.wilcoxon(nz, method="exact")
    ii["additional_reading_exact_nonzero"] = {
        "label": "LECTURA ADICIONAL: exacto sobre diferencias no nulas",
        "n": int(len(nz)), "stat": float(ex.statistic), "p": float(ex.pvalue)}
# signo de las diferencias: debe coincidir con la version cruda (f* > 0 comun)
ii["sign_agreement_with_raw"] = bool(np.array_equal(np.sign(d), np.sign(d_raw)))
out["ii_wilcoxon_gap_pso_cmaes"] = ii
print(f"\n(ii) Wilcoxon brecha: W={wx.statistic} p={wx.pvalue:.6f} "
      f"[{method_used}] ceros={n_zero} empates|d|={n_abs_ties}; "
      f"PSO<CMA {ii['n_pso_lower_gap']}, CMA<PSO {ii['n_cmaes_lower_gap']}")
print(f"     cruda: W={wx_raw.statistic} p={wx_raw.pvalue:.6f} "
      f"(stats_v3: {st_wx})")

# ==========================================================================
# (iii) Brechas por familia con IC bootstrap
# ==========================================================================
point = pr.groupby(["fam", "optimizer"]).gap.median().unstack()[OPTS]
stored = pd.DataFrame(S["a2_family_gaps"])[OPTS].reindex(point.index)
rep_fg = {"rounded4_equal": bool((point.round(4) == stored).all().all()),
          "max_abs_diff_vs_rounded": float((point - stored).abs().max().max())}
FAMS = sorted(point.index)
rng = np.random.default_rng(SEED)


def leader_credit(M: np.ndarray) -> tuple[np.ndarray, int]:
    """M: replicas x 7. Credito 1/k al minimo con la tolerancia del proyecto;
    devuelve (credito medio por optimizador, numero de replicas con empate)."""
    mn = M.min(axis=1, keepdims=True)
    tol = 1e-9 * np.maximum(1.0, np.abs(mn))
    W = (M - mn <= tol).astype(float)
    nt = int((W.sum(axis=1) > 1).sum())
    W /= W.sum(axis=1, keepdims=True)
    return W.mean(axis=0), nt


# arreglos por familia: instancia x semilla x optimizador
arr, clus_rows = {}, {}
for f in FAMS:
    sub = pr[pr.fam == f]
    insts = sorted(sub.instance.unique())
    cube = np.stack([sub[sub.instance == i].pivot(index="seed", columns="optimizer",
                                                  values="gap")[OPTS].to_numpy()
                     for i in insts])                      # n_i x 30 x 7
    arr[f] = cube
    cl = pd.Series(insts).str.split("_v").str[0].to_numpy()
    clus_rows[f] = {c: cube[cl == c].reshape(-1, len(OPTS))
                    for c in sorted(set(cl))}
    # control: la mediana del cubo reproduce el punto
    assert np.allclose(np.median(cube.reshape(-1, len(OPTS)), axis=0),
                       point.loc[f].to_numpy(), rtol=0, atol=0)

# (a) semillas dentro de instancia
boot_seed = {}
for f in FAMS:
    A = arr[f]
    ni, ns, _ = A.shape
    reps = []
    for s0 in range(0, B, CHUNK):
        nb = min(CHUNK, B - s0)
        idx = rng.integers(0, ns, size=(nb, ni, ns))
        G = A[np.arange(ni)[None, :, None], idx]          # nb x ni x ns x 7
        reps.append(np.median(G.reshape(nb, ni * ns, len(OPTS)), axis=1))
    boot_seed[f] = np.concatenate(reps)                    # B x 7

# (b) casos base dentro de familia
boot_clu = {}
for f in FAMS:
    cs = list(clus_rows[f])
    M = np.empty((B, len(OPTS)))
    for b_ in range(B):
        pick = rng.integers(0, len(cs), size=len(cs))
        M[b_] = np.median(np.concatenate([clus_rows[f][cs[j]] for j in pick]),
                          axis=0)
    boot_clu[f] = M


def ci(M):
    lo, hi = np.quantile(M, [0.025, 0.975], axis=0)
    return {o: [float(lo[j]), float(hi[j])] for j, o in enumerate(OPTS)}


lead_pt = {}
for f in FAMS:
    c, _ = leader_credit(point.loc[[f]].to_numpy())
    lead_pt[f] = {o: float(c[j]) for j, o in enumerate(OPTS) if c[j] > 0}
iii = {"point": df_full(point),
       "replication_vs_stats_v3": rep_fg,
       "n_base_cases_per_family": {f: len(clus_rows[f]) for f in FAMS},
       "n_instances_per_family": {f: int(arr[f].shape[0]) for f in FAMS},
       "ci95_seed_bootstrap": {f: ci(boot_seed[f]) for f in FAMS},
       "ci95_cluster_bootstrap": {f: ci(boot_clu[f]) for f in FAMS},
       # (2026-10-30, verificacion independiente) con 3 casos base hay 10
       # re-muestreos distintos y cada extremo tiene probabilidad 1/27 > 0.025:
       # los cuantiles caen en las medianas de caso extremas. No es un IC del 95 %.
       "ci95_cluster_bootstrap_note": (
           "ill-posed as a 95% interval for families with 3 base cases: it equals "
           "the min-max of the base-case medians (10 distinct resamples; 35 for "
           "STHE); kept as a labelled reading. Exact leader probabilities: "
           "run_sensitivity_extras.py"),
       "leader_point": lead_pt,
       "leader_stability_cluster": {}, "leader_ties_cluster_replicates": {},
       "additional_reading_leader_stability_seed": {
           "label": "LECTURA ADICIONAL (no pedida por el criterio)"},
       "n_distinct_cluster_resamples": {
           f: math.comb(2 * len(clus_rows[f]) - 1, len(clus_rows[f]))
           for f in FAMS}}
for f in FAMS:
    c, nt = leader_credit(boot_clu[f])
    iii["leader_stability_cluster"][f] = {o: float(c[j]) for j, o in enumerate(OPTS)}
    iii["leader_ties_cluster_replicates"][f] = nt
    c2, nt2 = leader_credit(boot_seed[f])
    iii["additional_reading_leader_stability_seed"][f] = {
        "share": {o: float(c2[j]) for j, o in enumerate(OPTS)}, "ties": nt2}
out["iii_family_gaps"] = iii
print(f"\n(iii) replicacion a2_family_gaps: {rep_fg}")
for f in FAMS:
    ls = iii["leader_stability_cluster"][f]
    top = sorted(ls.items(), key=lambda kv: -kv[1])[:3]
    print(f"    {f:8s} lider punto {lead_pt[f]}; estabilidad cluster "
          + ", ".join(f"{o} {v:.3f}" for o, v in top)
          + f"; empates {iii['leader_ties_cluster_replicates'][f]}")
    for o in ("PSO", "CMA-ES"):
        s_, c_ = iii["ci95_seed_bootstrap"][f][o], iii["ci95_cluster_bootstrap"][f][o]
        print(f"        {o:7s} {point.loc[f, o]:.4f}  semillas [{s_[0]:.4f},{s_[1]:.4f}]"
              f"  clusters [{c_[0]:.4f},{c_[1]:.4f}]")

# ==========================================================================
# (iv) IC de Welch y Holm de los siete contrastes A1
# ==========================================================================
med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]


def frac_wins(med):
    """Igual que run_a13_stats.py: credito 1/k ante empates."""
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


Wp, Wb = frac_wins(med_p), frac_wins(med_b)
clus_p = Wp.index.str.split("_v").str[0]
clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
iv, pv = {}, {}
for o in OPTS:
    pp = pd.Series(Wp[o].values, index=clus_p).groupby(level=0).mean().values
    pb = pd.Series(Wb[o].values, index=clus_b).groupby(level=0).mean().values
    w = welch_t_clusters(pp, pb)
    diff, denom, *_ = _welch_parts(np.asarray(pp, float), np.asarray(pb, float))
    stw = S["a1"][o]["welch"]
    same = all((w[x] == stw[x]) or (isinstance(stw[x], float) and math.isnan(stw[x])
                                    and math.isnan(w[x]))
               for x in ("diff", "t", "df", "p"))
    if denom > 0 and math.isfinite(w["df"]):
        tc = float(sps.t.ppf(0.975, w["df"]))
        lo, hi = diff - tc * denom, diff + tc * denom
        # formula de verify_paper_numbers.py (se = diff/t) sobre el JSON guardado
        se_v = stw["diff"] / stw["t"]
        tc_v = float(sps.t.ppf(0.975, stw["df"]))
        ci_v = [stw["diff"] - tc_v * se_v, stw["diff"] + tc_v * se_v]
        ci_ = [float(lo), float(hi)]
    else:
        tc, ci_, ci_v = None, None, None
    iv[o] = {"diff": w["diff"], "t": w["t"], "df": _nan2none(w["df"]),
             "p": w["p"], "se": float(denom), "t_crit_0.975": tc,
             "ci95_welch": ci_, "ci95_verify_formula_on_stored": ci_v,
             "recomputed_equals_stats_v3": bool(same),
             "role": "CONFIRMATORIO" if o == "PSO" else "exploratorio"}
    if ci_ is None:
        iv[o]["note"] = ("IC degenerado: varianza 0 en ambas suites "
                         "(random no gana ninguna instancia), df indefinido")
    pv[o] = w["p"]
hadj = holm(pv)
for o in OPTS:
    iv[o]["p_holm7"] = hadj[o]
# La coherencia de estos valores con el texto la comprueba verify_paper_numbers.py.
out["iv_a1_welch_ci_holm"] = {"contrasts": iv, "holm_over": OPTS}
print("\n(iv) Welch IC 95% y Holm (7):")
for o in OPTS:
    c_ = iv[o]["ci95_welch"]
    cs_ = "      n/a       " if c_ is None else f"[{c_[0]:+.4f},{c_[1]:+.4f}]"
    print(f"    {o:11s} diff={iv[o]['diff']:+.4f} {cs_} p={iv[o]['p']:.4e} "
          f"p_holm={hadj[o]:.4f} igual_stats_v3={iv[o]['recomputed_equals_stats_v3']}")

# ==========================================================================
# Sensibilidad al parser (stats_v3.json uso el parser por defecto)
# ==========================================================================
pr_d = load(None)
med_d = pr_d.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
R_d = med_d[base_idx].rank(axis=1).mean()
bk_d = pr_d.groupby("instance").best.min()
pr_d["gap"] = (pr_d.best - pr_d.instance.map(bk_d)) / \
    pr_d.instance.map(bk_d).abs().clip(lower=1e-12)
gb_d = pr_d.groupby(["instance", "optimizer"]).gap.median().unstack()[OPTS][base_idx]
wx_d = sps.wilcoxon(gb_d["PSO"], gb_d["CMA-ES"])
pt_d = pr_d.assign(fam=family_of(pr_d.instance).values) \
    .groupby(["fam", "optimizer"]).gap.median().unstack()[OPTS]
out["parser_sensitivity"] = {
    "n_values_differing_default_vs_round_trip":
        int((pr_d.best.to_numpy() != pr.best.to_numpy()).sum()),
    "mean_ranks_max_abs_diff": float((R_d - R).abs().max()),
    "wilcoxon_gap_stat_equal": float(wx_d.statistic) == float(wx.statistic),
    "wilcoxon_gap_p_equal": float(wx_d.pvalue) == float(wx.pvalue),
    "family_gap_point_max_abs_diff": float((pt_d - point).abs().max().max())}
print(f"\nparser: {out['parser_sensitivity']}")

# ==========================================================================
# LECTURA ADICIONAL, agregada DESPUES de ver la primera corrida (no cambia
# ningun criterio ni consume el generador): con 3 casos base por familia el
# bootstrap de clusters solo tiene 10 re-muestreos distintos (35 en STHE) y
# su intervalo refleja la dispersion ENTRE casos base. Esta tabla la muestra:
# brecha mediana por caso base (variantes y semillas juntas) y optimizador.
# ==========================================================================
gcase = pr.groupby(["clus", "optimizer"]).gap.median().unstack()[OPTS]
out["additional_reading_gap_by_base_case"] = {
    "label": ("LECTURA ADICIONAL (post hoc, descriptiva): mediana de la "
              "brecha por caso base sobre sus variantes y semillas"),
    "values": df_full(gcase)}

# (2026-10-30) sin tiempos de reloj en el JSON: make reproduce debe ser idempotente
(V3 / "a2_posthoc.json").write_text(json.dumps(out, indent=2, allow_nan=False),
                                    encoding="utf-8")
print(f"\nresults/v3/a2_posthoc.json escrito ({time.time() - T0:.1f} s)")
