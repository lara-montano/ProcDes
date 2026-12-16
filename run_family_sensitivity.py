"""Sensibilidad del contraste de suites al nivel de agrupamiento (auditoria §53.1).

MOTIVO
------
La auditoria adversarial del 2026-08-03 encontro que las fracciones de victoria
por caso base estan correlacionadas dentro de familia (ICC ~0.65 para PSO), y que
el control negativo A5 simulo clusters independientes, sin efecto de familia. El
analisis primario (cluster = caso base, pre-declarado en el plan v3.1) queda como
primario; este script cuantifica cuanto cambia el contraste si la unidad sube un
nivel, a la familia, y lo deja como artefacto citable para el SI y Limitations.

PROTOCOLO (declarado antes de correr; el pipeline de agregacion es el de
run_a13_stats.py: mediana sobre 30 semillas, credito de empates 1/k con
tol 1e-9*max(1,|min|), HENYG excluido)
---------------------------------------------------------------------------
1. Fracciones de victoria por cluster en tres agrupamientos:
   a. PRIMARIO   proceso por caso base (19) vs BBOB por funcion (24) — debe
                 reproducir exactamente stats_v3.json (regresion interna).
   b. FAMILIA    proceso por familia (6) vs BBOB por funcion (24).
   c. SIMETRICO  proceso por familia (6) vs BBOB por clase canonica (5:
                 f01-f05 separables, f06-f09 condicionamiento bajo/moderado,
                 f10-f14 unimodales mal condicionadas, f15-f19 multimodales con
                 estructura, f20-f24 multimodales con estructura debil).
2. Welch t (la1.stats.welch_t_clusters) para PSO y CMA-ES en cada agrupamiento.
3. ICC(1) (ANOVA de un factor) de las fracciones por caso base dentro de las
   familias de proceso, y dentro de las clases canonicas de BBOB, para PSO y
   CMA-ES: cuantifica la dependencia que motiva el analisis.

Salida: results/v3/family_sensitivity.json
Uso:    ~/.venvs/la1/bin/python run_family_sensitivity.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.stats import welch_t_clusters

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
FAM_PREFIX = {"HEN": "HEN", "STHE": "STHE", "COL": "COLUMN", "CSTR": "REACTOR",
              "FLASH": "FLASH", "BATCH": "BATCH"}
BBOB_CLASS = {**{f"f{i:02d}": "separable" for i in range(1, 6)},
              **{f"f{i:02d}": "low-cond" for i in range(6, 10)},
              **{f"f{i:02d}": "high-cond" for i in range(10, 15)},
              **{f"f{i:02d}": "multi-strong" for i in range(15, 20)},
              **{f"f{i:02d}": "multi-weak" for i in range(20, 25)}}


def frac_wins(med: pd.DataFrame) -> pd.DataFrame:
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


def family_of(instance: str) -> str:
    head = instance.split("_")[0]
    for pre, fam in FAM_PREFIX.items():
        if head.startswith(pre):
            return fam
    raise ValueError(instance)


def icc1(groups: list[np.ndarray]) -> float:
    """ICC(1) por ANOVA de un factor (Shrout-Fleiss caso 1, grupos desiguales)."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], float)
    means = np.array([g.mean() for g in groups])
    grand = np.concatenate(groups).mean()
    n_tot = ns.sum()
    ss_b = float((ns * (means - grand) ** 2).sum())
    ss_w = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (n_tot - k)
    n0 = (n_tot - (ns ** 2).sum() / n_tot) / (k - 1)
    return float((ms_b - ms_w) / (ms_b + (n0 - 1) * ms_w))


def main() -> None:
    pr = pd.read_csv(V3 / "baselines_process_30seeds.csv")
    pr = pr[~pr.instance.str.startswith("HENYG")]
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv")
    med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)

    case_p = Wp.index.str.split("_v").str[0]
    func_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    fam_p = pd.Index([family_of(i) for i in Wp.index])
    class_b = func_b.map(BBOB_CLASS)

    S = json.loads((V3 / "stats_v3.json").read_text())
    out = {"fecha": "2026-08-03", "script": "run_family_sensitivity.py",
           "protocolo": "mediana 30 semillas, empates 1/k, HENYG excluido; "
                        "Welch por cluster en 3 agrupamientos", "resultados": {}}

    groupings = {
        "primario_19v24": (case_p, func_b),
        "familia_6v24": (fam_p, func_b),
        "simetrico_6v5": (fam_p, class_b),
    }
    for opt in ("PSO", "CMA-ES"):
        out["resultados"][opt] = {}
        for gname, (gp, gb) in groupings.items():
            fp = Wp[opt].groupby(gp).mean().to_numpy()
            fb = Wb[opt].groupby(gb).mean().to_numpy()
            w = welch_t_clusters(fp, fb)
            out["resultados"][opt][gname] = {
                "n_clusters": [len(fp), len(fb)],
                "diff": w["diff"], "t": w["t"], "df": w["df"], "p": w["p"]}
        base_fracs = Wp[opt].groupby(case_p).mean()
        fams = pd.Index([family_of(c) for c in base_fracs.index])
        out["resultados"][opt]["icc_proceso_por_familia"] = icc1(
            [base_fracs[fams == f].to_numpy() for f in fams.unique()])
        func_fracs = Wb[opt].groupby(func_b).mean()
        classes = func_fracs.index.map(BBOB_CLASS)
        out["resultados"][opt]["icc_bbob_por_clase"] = icc1(
            [func_fracs[classes == c].to_numpy() for c in classes.unique()])

    # regresion interna: el agrupamiento primario debe reproducir stats_v3
    for opt in ("PSO", "CMA-ES"):
        got = out["resultados"][opt]["primario_19v24"]["p"]
        ref = S["a1"][opt]["welch"]["p"]
        assert abs(got - ref) < 1e-12, f"{opt}: primario {got} != stats_v3 {ref}"
    out["regresion_vs_stats_v3"] = "PASS (p identicos en el agrupamiento primario)"

    (V3 / "family_sensitivity.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))
    for opt in ("PSO", "CMA-ES"):
        r = out["resultados"][opt]
        print(f"{opt}: primario p={r['primario_19v24']['p']:.4g}  "
              f"familia p={r['familia_6v24']['p']:.4g}  "
              f"simetrico p={r['simetrico_6v5']['p']:.4g}  "
              f"ICC proc={r['icc_proceso_por_familia']:.3f}  "
              f"ICC bbob={r['icc_bbob_por_clase']:.3f}")
    print("-> results/v3/family_sensitivity.json")


if __name__ == "__main__":
    main()
