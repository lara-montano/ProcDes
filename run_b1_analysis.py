"""B1 — Analisis del barrido de reinicios y presupuesto (ramas pre-declaradas).

Aplica los criterios del encabezado de `run_b1_sweep.py` / plan_v3 §B1 v3.1:

- "Mejor variante" de CMA-ES por nivel = menor brecha relativa mediana sobre
  los 19 casos base a ese nivel (se elige a favor de CMA-ES: conservador).
- Contraste primario por nivel: victorias head-to-head de PSO sobre la mejor
  variante (mediana de 30 semillas por caso base; empates a <1e-12 relativos
  excluidos), test exacto de signos UNILATERAL (binomial, p=1/2), Bonferroni
  x3 niveles. Es el confirmatorio (ii) de §0.1.2.
- Rama (i): gana fraccion Y p<0.05 corregida en LOS TRES niveles.
- Rama (ii): se cumple a 1x, falla a 4x o 16x.
- Rama (iii): brecha mediana de la mejor variante en los 3 HEN base a 1x
  queda a <0.05 de la de PSO -> decision del autor.

Brechas relativas: al mejor conocido por (instancia, nivel) sobre la UNION del
campo B1 y los datos v3 de 30 semillas al presupuesto base (solo nivel 1).

Uso:  ~/.venvs/la1/bin/python run_b1_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
VARIANTS = ("CMA-ES", "IPOP", "BIPOP")
TIE_TOL = 1e-12

df = pd.read_csv(V3 / "b1_sweep.csv")
base = [n for n in df.instance.unique() if not n.startswith("HENYG")]
assert len(base) == 19, base
hen_base = [n for n in base if n.startswith("HEN")]

# mejor conocido por (instancia, nivel): union del campo B1 y, a nivel 1, v3
v3p = pd.read_csv(V3 / "baselines_process_30seeds.csv")
best_v3 = v3p.groupby("instance").best.min()
bk = df.groupby(["instance", "level"]).best.min().rename("bk").reset_index()
bk["bk"] = bk.apply(lambda r: min(r.bk, best_v3.get(r.instance, np.inf))
                    if r.level == 1 else r.bk, axis=1)
df = df.merge(bk, on=["instance", "level"])
df["gap"] = (df.best - df.bk) / df.bk.abs().clip(lower=1e-12)

med = df.groupby(["instance", "level", "optimizer"]).best.median().unstack()
gapmed = df.groupby(["instance", "level", "optimizer"]).gap.median().unstack()

out = {"date": "2026-08", "levels": [int(x) for x in sorted(df.level.unique())],
       "n_seeds": int(df.seed.nunique())}
print(f"{'nivel':>5s} {'mejor var.':>10s} {'gap var':>8s} {'gap PSO':>8s} "
      f"{'H2H PSO':>8s} {'p-signo':>9s} {'p*3':>9s}  criterio(i)")
levels_ok = {}
for lv in out["levels"]:
    g = gapmed.xs(lv, level="level").loc[base]
    var = min(VARIANTS, key=lambda v: g[v].median())
    m = med.xs(lv, level="level").loc[base]
    diff = m["PSO"] - m[var]
    ties = diff.abs() <= TIE_TOL * m[var].abs().clip(lower=1e-12)
    wins = int((diff[~ties] < 0).sum())
    n = int((~ties).sum())
    p = float(sps.binomtest(wins, n, 0.5, alternative="greater").pvalue)
    p3 = min(1.0, 3 * p)
    ok = (wins > n - wins) and (p3 < 0.05)
    levels_ok[lv] = ok
    out[f"level_{int(lv)}"] = {
        "best_variant": var,
        "gap_median": {o: float(g[o].median()) for o in g.columns},
        "h2h_pso_wins": wins, "n_untied": n, "p_sign": p, "p_bonf3": p3,
        "criterion_i": bool(ok)}
    print(f"{lv:5d} {var:>10s} {g[var].median():8.3f} {g['PSO'].median():8.3f} "
          f"{wins:5d}/{n:2d} {p:9.2e} {p3:9.2e}  {'PASS' if ok else 'FAIL'}")

# rama (iii): HEN a nivel 1
g1 = gapmed.xs(1, level="level")
var1 = out["level_1"]["best_variant"]
hen_gap_var = float(g1.loc[hen_base, var1].median())
hen_gap_pso = float(g1.loc[hen_base, "PSO"].median())
iii = (hen_gap_var - hen_gap_pso) < 0.05
out["branch_iii"] = {"hen_gap_best_variant": hen_gap_var,
                     "hen_gap_pso": hen_gap_pso, "closes": bool(iii)}

if all(levels_ok.values()):
    branch = ("(i) PERSISTE: la ventaja de PSO sobre la mejor variante de "
              "CMA-ES sobrevive reinicios y 16x presupuesto")
elif levels_ok.get(1) and not all(levels_ok.values()):
    branch = "(ii) DESAPARECE CON PRESUPUESTO: valida solo a ~100d"
else:
    branch = "ninguna: la ventaja no es significativa ni a 1x"
if iii:
    branch += " | ADEMAS rama (iii): reinicios cierran HEN a 1x -> DECISION DEL AUTOR"
out["branch"] = branch

# HENYG y por familia, para el registro
henyg = [n for n in df.instance.unique() if n.startswith("HENYG")]
out["henyg_gap_level1"] = json.loads(
    gapmed.xs(1, level="level").loc[henyg].round(4).to_json())
out["hen_gap_by_level"] = {
    str(lv): {o: float(gapmed.xs(lv, level="level").loc[hen_base, o].median())
              for o in gapmed.columns} for lv in out["levels"]}

(V3 / "b1_analysis.json").write_text(json.dumps(out, indent=2),
                                     encoding="utf-8")
print(f"\nHEN nivel 1: mejor variante gap {hen_gap_var:.3f} vs PSO "
      f"{hen_gap_pso:.3f} -> rama (iii) {'SI' if iii else 'no'}")
print(f"\nRAMA B1: {branch}")
print("results/v3/b1_analysis.json escrito")
