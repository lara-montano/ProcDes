"""Sensibilidad del analisis de victorias a una tolerancia de empate PRACTICA.

MOTIVO (objecion del arbitro)
-----------------------------
run_a13_stats.py declara empate si |med - min| <= 1e-9*max(1,|min|). Esa
tolerancia es NUMERICA (absorbe ruido de punto flotante), no PRACTICA: dos
disenos cuyo costo difiere en 0.01 % cuentan como victoria de uno solo. Este
script recalcula, desde las MISMAS medianas de 30 semillas, el reparto de
victorias con una tolerancia de empate practica, y reporta cuanto cambian el
contraste confirmatorio de PSO y la tau de Kendall entre suites.

DISENO PRE-DECLARADO (copiado de la tarea, antes de correr)
-----------------------------------------------------------
Recompute, from the stored 30-seed medians, the win-share analysis under a
PRACTICAL tie tolerance tol in {1e-3, 1e-2} (and report the current 1e-9 rule
as reference, which must reproduce stats_v3.json exactly).
- Process instances (168, exclude HENYG): optimizer j is tied with the best if
  m_j - m_best <= tol * |m_best| (objectives are costs, so relative cost
  difference is the practical scale).
- BBOB instances (1,080): tie if m_j - m_best <= tol * max(m_best - f_opt, 1e-8),
  where f_opt is the known optimum of that ioh problem (fid, d, instance) from
  problem.optimum.y; i.e. relative to the precision attained, with COCO's 1e-8
  as floor. Also report BBOB under the unchanged 1e-9 rule as an alternative
  (process tolerance changed, BBOB not).
- Ties get 1/k credit as in run_a13_stats.py.
For each tol report: win shares per optimizer in both suites; number of
instances whose winner set changes vs the 1e-9 rule; the cluster Welch contrast
(process minus BBOB) for all 7 optimizers with Holm-adjusted p over the 7;
Kendall tau without random with the same cluster bootstrap CI procedure as
run_a13_stats.py (B=2000, rng default_rng(20260801) created fresh for this
computation).

CRITERIOS PRE-DECLARADOS (copiados de la tarea, no se cambian tras ver datos)
-----------------------------------------------------------------------------
Pre-declared criteria: (1) the confirmatory PSO contrast is robust at a
tolerance if its Welch p < 0.05 and the difference stays positive; (2) the tau
band (tau<=0 inversion; 0<tau<0.6 weak transfer; >=0.6 partial) is reported per
tolerance; (3) the transfer conclusion is reported as changed if the band
reaches partial transfer.

DECISIONES DE IMPLEMENTACION (declaradas antes de correr)
---------------------------------------------------------
- Lecturas: REF (regla 1e-9 en ambas suites); PRIMARIA tol (proceso practico +
  BBOB practico); ALTERNATIVA tol (proceso practico + BBOB con regla 1e-9). Los
  criterios se evaluan en PRIMARIA y ALTERNATIVA de cada tol; la PRIMARIA es la
  que el diseno define, la ALTERNATIVA es la pedida como alternativa.
- "Winner set" de una instancia = conjunto de optimizadores con credito > 0.
  Se cuenta cuantas instancias cambian de conjunto respecto de REF, y si el
  conjunto crecio, se encogio u otra cosa.
- IC de tau: el MISMO procedimiento de run_a13_stats.py (re-muestreo de casos
  base y de funciones con RNG.choice, concat, media, tau sin random, cuantiles
  2.5/97.5), con un default_rng(20260801) NUEVO en cada lectura. Asi todas las
  lecturas usan los mismos re-muestreos de clusters (comparacion pareada).
  Consecuencia conocida: en run_a13_stats.py el RNG llega a la tau DESPUES de
  que A1 consumio el flujo (permutacion studentizada + bootstrap por cada uno
  de los 7 optimizadores), asi que el IC de REF con RNG nuevo NO tiene por que
  coincidir con stats_v3.json. Para la prueba de reproduccion exacta se replica
  ademas ese flujo (mismas llamadas, mismo orden) y se compara.
- Holm: ajuste step-down sobre los 7 p de Welch de cada lectura (random entra
  con p = 1 cuando no gana en ninguna suite, convencion de welch_t_clusters).
- Lectura de CSV con float_precision='round_trip' (regla del proyecto). Como
  run_a13_stats.py uso el parser por defecto de pandas, la prueba de
  reproduccion se corre con ambos parsers y se reporta si coinciden.
- LECTURA ADICIONAL (declarada por el analista ANTES de correr, fuera de los
  criterios de la tarea): con el piso 1e-8, la regla BBOB primaria da un umbral
  absoluto tol*1e-8 (1e-11 o 1e-10) en instancias resueltas, MAS ESTRICTO que
  la regla 1e-9*max(1,|min|) (~1e-7 con |f_opt|~100). Puede romper empates
  entre metodos que ambos alcanzaron el objetivo final de COCO. La lectura
  adicional "COCO" agrega: j empata tambien si m_j - f_opt <= 1e-8. Se reporta
  etiquetada como adicional; no sustituye a la primaria.
- ANADIDO TRAS LA PRIMERA CORRIDA (descriptivo, no toca criterios ni lecturas):
  IC 95 % de Welch de cada diferencia (diff +- t_{0.975,df}*SE), porque
  main.tex cita ese intervalo para el contraste de PSO.

Salida: results/v3/sens_tie_tolerance.json
Uso:    ~/.venvs/la1/bin/python run_sens_tie_tolerance.py
"""
from __future__ import annotations

# Un hilo BLAS por proceso ANTES de importar numpy (mismo bloque que
# run_v3_baselines.py). Aqui no hay paralelismo: el analisis es ligero.
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import importlib.metadata as md
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from la1.stats import (cluster_bootstrap_diff, studentized_permutation,
                       welch_t_clusters)

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
TOLS = (1e-3, 1e-2)
B_TAU = 2000
SEED_TAU = 20260801
COCO_FLOOR = 1e-8
MASK_NR = np.array([o != "random" for o in OPTS])


# ---------- carga ----------
def load(parser: str | None):
    """Medianas (instancia x optimizador) como en run_a13_stats.py."""
    kw = {} if parser is None else {"float_precision": parser}
    pr_all = pd.read_csv(V3 / "baselines_process_30seeds.csv", **kw)
    pr = pr_all[~pr_all.instance.str.startswith("HENYG")]
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv", **kw)
    assert pr.instance.nunique() == 164 and bb.instance.nunique() == 1080
    assert pr.groupby(["instance", "optimizer"]).seed.nunique().eq(30).all()
    assert bb.groupby(["instance", "optimizer"]).seed.nunique().eq(30).all()
    med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    return med_p, med_b


def bbob_fopt(index: pd.Index) -> pd.Series:
    """f_opt de cada problema ioh (fid, instancia, d) via problem.optimum.y."""
    import ioh
    vals = {}
    for name in index:
        _, f, i, d = name.split("_")              # BBOB_fXX_iY_dZZ
        p = ioh.get_problem(int(f[1:]), instance=int(i[1:]), dimension=int(d[1:]),
                            problem_class=ioh.ProblemClass.BBOB)
        vals[name] = float(p.optimum.y)
    return pd.Series(vals).reindex(index)


# ---------- reglas de empate (devuelven matriz booleana instancia x opt) ----------
def tied_ref(med):
    """Regla vigente de run_a13_stats.py, copiada literalmente."""
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    return med.sub(mn, axis=0).le(tol, axis=0)


def tied_proc(med, tol):
    """Proceso: m_j - m_best <= tol*|m_best| (diferencia relativa de costo)."""
    mn = med.min(axis=1)
    return med.sub(mn, axis=0).le(tol * mn.abs(), axis=0)


def tied_bbob(med, tol, fopt):
    """BBOB: m_j - m_best <= tol*max(m_best - f_opt, 1e-8)."""
    mn = med.min(axis=1)
    thr = tol * np.maximum(mn - fopt, COCO_FLOOR)
    return med.sub(mn, axis=0).le(thr, axis=0)


def tied_bbob_coco(med, tol, fopt):
    """LECTURA ADICIONAL: la primaria, o bien j alcanzo f_opt + 1e-8."""
    return tied_bbob(med, tol, fopt) | med.sub(fopt, axis=0).le(COCO_FLOOR, axis=0)


def credit(tied):
    """Credito fraccional 1/k entre los k empatados (igual que frac_wins)."""
    W = tied.astype(float)
    return W.div(W.sum(axis=1), axis=0)


# ---------- piezas del analisis (identicas a run_a13_stats.py) ----------
def clusters(Wp, Wb):
    clus_p = Wp.index.str.split("_v").str[0]
    clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    return clus_p, clus_b


def cluster_props(Wp, Wb, o, clus_p, clus_b):
    wp = pd.Series(Wp[o].values, index=clus_p)
    wb = pd.Series(Wb[o].values, index=clus_b)
    return wp, wb, wp.groupby(level=0).mean().values, wb.groupby(level=0).mean().values


def tau(x, y):
    return float(sps.kendalltau(x, y).statistic)


def tau_boot(Wp, Wb, clus_p, clus_b, rng):
    """Bootstrap de clusters de run_a13_stats.py (A2), con el rng recibido."""
    pc, bc = np.array(sorted(set(clus_p))), np.array(sorted(set(clus_b)))
    taus = np.empty(B_TAU)
    for i in range(B_TAU):
        cp = rng.choice(pc, len(pc)); cb = rng.choice(bc, len(bc))
        wpb = pd.concat([Wp[clus_p == c] for c in cp])
        wbb = pd.concat([Wb[clus_b == c] for c in cb])
        sp = wpb.mean().reindex(OPTS).to_numpy()[MASK_NR]
        sb = wbb.mean().reindex(OPTS).to_numpy()[MASK_NR]
        taus[i] = tau(sp, sb)
    return [float(np.quantile(taus, q)) for q in (0.025, 0.975)], taus


def band_of(t):
    return ("inversion" if t <= 0 else
            "weak transfer" if t < 0.6 else "partial transfer")


def holm(pvals):
    """Holm step-down; devuelve p ajustados en el orden de entrada."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def analyse(Wp, Wb):
    """Shares, Welch + Holm (7 optimizadores) y tau con IC (rng nuevo)."""
    clus_p, clus_b = clusters(Wp, Wb)
    welch = {}
    for o in OPTS:
        _, _, pp, pb = cluster_props(Wp, Wb, o, clus_p, clus_b)
        welch[o] = welch_t_clusters(pp, pb)
        se = float(np.sqrt(pp.var(ddof=1) / len(pp) + pb.var(ddof=1) / len(pb)))
        df = welch[o]["df"]
        if se > 0 and np.isfinite(df):
            tc = float(sps.t.ppf(0.975, df))
            welch[o]["ci95_derived"] = [welch[o]["diff"] - tc * se,
                                        welch[o]["diff"] + tc * se]
        else:
            welch[o]["ci95_derived"] = None
    adj = holm([welch[o]["p"] for o in OPTS])
    for o, a in zip(OPTS, adj):
        welch[o]["p_holm7"] = float(a)
    sp = np.array([Wp[o].mean() for o in OPTS])
    sb = np.array([Wb[o].mean() for o in OPTS])
    t_all, t_nr = tau(sp, sb), tau(sp[MASK_NR], sb[MASK_NR])
    ci, taus = tau_boot(Wp, Wb, clus_p, clus_b, np.random.default_rng(SEED_TAU))
    return {
        "share_process": dict(zip(OPTS, map(float, sp))),
        "share_bbob": dict(zip(OPTS, map(float, sb))),
        "n_tied_instances": {"process": int((Wp.max(axis=1) < 1.0).sum()),
                             "bbob": int((Wb.max(axis=1) < 1.0).sum())},
        "welch_process_minus_bbob": welch,
        "tau": {"with_random": t_all, "no_random": t_nr,
                "ci95_no_random_fresh_rng": ci,
                "boot_frac_tau_ge_0.6": float(np.mean(taus >= 0.6)),
                "boot_frac_tau_le_0": float(np.mean(taus <= 0)),
                "band_no_random": band_of(t_nr)},
    }


def set_changes(tied_new, tied_ref_, fam=None):
    """Instancias cuyo conjunto ganador cambia respecto de REF."""
    diff = (tied_new != tied_ref_).any(axis=1)
    grew = diff & (tied_new | ~tied_ref_).all(axis=1)      # ref subconjunto de new
    shrank = diff & (tied_ref_ | ~tied_new).all(axis=1)    # new subconjunto de ref
    out = {"n_changed": int(diff.sum()), "n_grew": int(grew.sum()),
           "n_shrank": int(shrank.sum()),
           "n_other": int((diff & ~grew & ~shrank).sum())}
    if fam is not None:
        out["by_group"] = {k: int(v) for k, v in
                           diff.groupby(fam).sum().items() if v > 0}
    return out, diff


def winner_sets(tied, idx):
    return {i: [o for o in OPTS if tied.loc[i, o]] for i in idx}


def criteria(res):
    w = res["welch_process_minus_bbob"]["PSO"]
    t = res["tau"]["no_random"]
    return {"c1_pso_robust": bool(w["p"] < 0.05 and w["diff"] > 0),
            "c1_detail": {"diff": w["diff"], "p": w["p"], "p_holm7": w["p_holm7"]},
            "c2_band": band_of(t),
            "c3_transfer_conclusion_changed": band_of(t) == "partial transfer"}


def _clean(x):
    """NaN -> None para JSON estricto; tipos numpy -> nativos."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if math.isnan(x):
            return None
        return ("inf" if x > 0 else "-inf") if math.isinf(x) else x
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------- prueba de reproduccion exacta de stats_v3.json ----------
def _eq(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def reproduce_stats_v3(med_p, med_b):
    """Regla 1e-9 + flujo de RNG de run_a13_stats.py; compara campo a campo."""
    ref = json.loads((V3 / "stats_v3.json").read_text())
    Wp, Wb = credit(tied_ref(med_p)), credit(tied_ref(med_b))
    clus_p, clus_b = clusters(Wp, Wb)
    rng = np.random.default_rng(SEED_TAU)          # flujo compartido como en A1-A2
    checks, mism = 0, []

    def chk(key, got, exp):
        nonlocal checks
        checks += 1
        if not _eq(got, exp):
            mism.append({"key": key, "got": got, "stored": exp})

    chk("ties.process", int((Wp.max(axis=1) < 1.0).sum()), ref["ties"]["process"])
    chk("ties.bbob", int((Wb.max(axis=1) < 1.0).sum()), ref["ties"]["bbob"])
    for o in OPTS:
        wp, wb, pp, pb = cluster_props(Wp, Wb, o, clus_p, clus_b)
        wgt = welch_t_clusters(pp, pb)
        stu = studentized_permutation(pp, pb, n_perm=10_000, rng=rng)
        cw, cn = wp.groupby(level=0).sum().values, wp.groupby(level=0).count().values
        bw, bn = wb.groupby(level=0).sum().values, wb.groupby(level=0).count().values
        boo = cluster_bootstrap_diff(cw, cn, bw, bn, n_boot=10_000, rng=rng)
        r = ref["a1"][o]
        chk(f"a1.{o}.proc_frac", float(Wp[o].mean()), r["proc_frac"])
        chk(f"a1.{o}.bbob_frac", float(Wb[o].mean()), r["bbob_frac"])
        for k in ("diff", "t", "df", "p"):
            chk(f"a1.{o}.welch.{k}", wgt[k], r["welch"][k])
        chk(f"a1.{o}.stud_perm.p", stu["p"], r["stud_perm"]["p"])
        chk(f"a1.{o}.boot_ci_descr", [boo["lo"], boo["hi"]], r["boot_ci_descr"])
    sp = np.array([Wp[o].mean() for o in OPTS])
    sb = np.array([Wb[o].mean() for o in OPTS])
    chk("a2_tau.tau_with_random", tau(sp, sb), ref["a2_tau"]["tau_with_random"])
    chk("a2_tau.tau_no_random", tau(sp[MASK_NR], sb[MASK_NR]),
        ref["a2_tau"]["tau_no_random"])
    ci_stream, _ = tau_boot(Wp, Wb, clus_p, clus_b, rng)
    chk("a2_tau.ci95_no_random (flujo RNG replicado)", ci_stream,
        ref["a2_tau"]["ci95_no_random"])
    chk("a2_tau.predeclared_band", band_of(tau(sp[MASK_NR], sb[MASK_NR])),
        ref["a2_tau"]["predeclared_band"])
    return {"n_checks": checks, "n_mismatch": len(mism), "mismatches": mism,
            "exact": len(mism) == 0}


# ---------- principal ----------
def main() -> None:
    t0 = time.time()
    out: dict = {
        "script": "run_sens_tie_tolerance.py", "date": "2026-10-30",
        "purpose": "tolerancia de empate practica (objecion del arbitro)",
        "criteria": ("(1) the confirmatory PSO contrast is robust at a tolerance "
                     "if its Welch p < 0.05 and the difference stays positive; "
                     "(2) the tau band (tau<=0 inversion; 0<tau<0.6 weak transfer; "
                     ">=0.6 partial) is reported per tolerance; (3) the transfer "
                     "conclusion is reported as changed if the band reaches "
                     "partial transfer."),
        "env": {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__, "scipy": md.version("scipy"),
                "ioh": md.version("ioh"),
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        "tau_ci_rng": f"default_rng({SEED_TAU}) nuevo por lectura, B={B_TAU}",
    }

    # 1. reproduccion exacta con ambos parsers
    med_p, med_b = load("round_trip")
    med_p0, med_b0 = load(None)
    out["instrumentation_check"] = {
        "round_trip_parser": reproduce_stats_v3(med_p, med_b),
        "default_parser_as_run_a13": reproduce_stats_v3(med_p0, med_b0),
        "median_cells_differing_between_parsers": {
            "process": int((med_p != med_p0).sum().sum()),
            "bbob": int((med_b != med_b0).sum().sum()),
            "max_abs_diff_process": float((med_p - med_p0).abs().max().max()),
            "max_abs_diff_bbob": float((med_b - med_b0).abs().max().max())},
    }
    ic = out["instrumentation_check"]
    print(f"reproduccion stats_v3.json: round_trip "
          f"{ic['round_trip_parser']['n_checks'] - ic['round_trip_parser']['n_mismatch']}"
          f"/{ic['round_trip_parser']['n_checks']}, default "
          f"{ic['default_parser_as_run_a13']['n_checks'] - ic['default_parser_as_run_a13']['n_mismatch']}"
          f"/{ic['default_parser_as_run_a13']['n_checks']}")
    if not ic["round_trip_parser"]["exact"]:
        print("AVISO: la regla 1e-9 con round_trip NO reproduce stats_v3.json")

    # 2. f_opt de BBOB y precision alcanzada
    fopt = bbob_fopt(med_b.index)
    prec = med_b.min(axis=1) - fopt
    out["bbob_fopt"] = {
        "source": "ioh.get_problem(fid, instance=iid, dimension=d).optimum.y",
        "min_mbest_minus_fopt": float(prec.min()),
        "n_mbest_within_1e-8": int((prec <= COCO_FLOOR).sum()),
        "n_mbest_negative_gap": int((prec < 0).sum()),
        "median_mbest_minus_fopt": float(prec.median())}

    fam_p = med_p.index.str.split("_").str[0].map(
        lambda s: {"COL": "COLUMN", "CSTR": "REACTOR"}.get(s, s))
    fun_b = med_b.index.str.extract(r"BBOB_(f\d+)_", expand=False)

    T_ref_p, T_ref_b = tied_ref(med_p), tied_ref(med_b)
    readings = {}

    def run(name, Tp, Tb, rule):
        res = analyse(credit(Tp), credit(Tb))
        chp, dp = set_changes(Tp, T_ref_p, fam_p)
        chb, _ = set_changes(Tb, T_ref_b, fun_b)
        res["rule"] = rule
        res["winner_set_changes_vs_ref"] = {"process": chp, "bbob": chb}
        res["process_changed_instances"] = {
            i: {"ref": [o for o in OPTS if T_ref_p.loc[i, o]],
                "new": [o for o in OPTS if Tp.loc[i, o]]}
            for i in med_p.index[dp.values]}
        res["criteria"] = criteria(res)
        readings[name] = res
        s = res["share_process"]; b = res["share_bbob"]
        w = res["welch_process_minus_bbob"]["PSO"]; t = res["tau"]
        print(f"{name:34s} PSO {s['PSO']:.3f}/{b['PSO']:.3f} CMA {s['CMA-ES']:.3f}/"
              f"{b['CMA-ES']:.3f}  dPSO {w['diff']:+.3f} p={w['p']:.2e} "
              f"holm={w['p_holm7']:.2e}  tau_nr {t['no_random']:+.3f} "
              f"[{t['ci95_no_random_fresh_rng'][0]:+.3f},"
              f"{t['ci95_no_random_fresh_rng'][1]:+.3f}] "
              f"chg {chp['n_changed']}/{chb['n_changed']}  ({time.time()-t0:.0f}s)",
              flush=True)

    run("ref_1e-09", T_ref_p, T_ref_b,
        "1e-9*max(1,|min|) en ambas suites (run_a13_stats.py)")
    for tol in TOLS:
        tag = f"{tol:.0e}"
        Tp = tied_proc(med_p, tol)
        run(f"tol_{tag}_primary", Tp, tied_bbob(med_b, tol, fopt),
            f"proceso tol*|m_best|; BBOB tol*max(m_best-f_opt,1e-8); tol={tol}")
        run(f"tol_{tag}_alt_bbob_1e-9", Tp, T_ref_b,
            f"proceso tol*|m_best|; BBOB regla 1e-9 sin cambio; tol={tol}")
        run(f"tol_{tag}_additional_coco_target", Tp, tied_bbob_coco(med_b, tol, fopt),
            f"ADICIONAL (no criterio de la tarea): primaria + empate si "
            f"m_j - f_opt <= 1e-8; tol={tol}")
    out["readings"] = readings

    # 3. veredictos por criterio (solo lecturas primaria y alternativa)
    out["verdicts"] = {
        k: v["criteria"] for k, v in readings.items()
        if k.endswith("_primary") or "_alt_" in k}
    out["verdicts_additional_reading"] = {
        k: v["criteria"] for k, v in readings.items() if "additional" in k}
    # (2026-10-30) sin tiempos de reloj en el JSON: make reproduce debe ser idempotente
    print(f"tiempo: {time.time() - t0:.1f} s")

    (V3 / "sens_tie_tolerance.json").write_text(
        json.dumps(_clean(out), indent=2, allow_nan=False), encoding="utf-8")
    print("results/v3/sens_tie_tolerance.json escrito")


if __name__ == "__main__":
    main()
