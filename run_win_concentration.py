"""Concentracion por familia de las victorias, contrastes de los siete optimizadores en
todos los analisis de la Tabla 2, y paso inicial de CMA-ES frente al ancho de las variables
(añadido el 2026-11-24).

MOTIVO
------
El texto compara entre las suites la cuota de victorias de cada optimizador. Este script da,
para los siete optimizadores y cada fila de la Tabla 2, el contraste por cluster con su
correccion de Holm y las familias de las que salen las victorias. Tambien mide, por caso base,
el paso inicial isotropico de CMA-ES (un cuarto del ancho mediano de la caja) contra el ancho
de cada variable, que distingue el efecto de las cajas de anchos desiguales del mal
condicionamiento del objetivo.

CRITERIO
--------
Ninguno: es descriptivo y se añadio despues de conocer los resultados principales. No vuelve
a correr optimizadores.

DEFINICIONES
------------
Analisis: los ocho de run_sensitivity_extras.py, las dos tolerancias de empate de
run_sens_tie_tolerance.py y la codificacion saturada de run_hen_fixed_charge.py, es decir las
once filas de la Tabla 2. Los p de Welch y de Holm (siete pruebas) de las diez primeras se
leen de sus artefactos; los de la codificacion saturada se calculan aqui con la misma funcion
y se comprueba que los de PSO y CMA-ES coinciden con los guardados.
Victorias: regla de empates del articulo (frac_wins, tolerancia relativa 1e-9, credito 1/k).
Cuota fuera de FLASH: media del credito sobre las 137 instancias de las otras cinco familias.
Paso inicial: 0.25 * mediana(ancho) / ancho, por variable de cada caso base.

Salida: results/v3/win_concentration.json y manuscrito/SI/tables/win_{contrasts,families}.tex
Uso:    ~/.venvs/la1/bin/python run_win_concentration.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_sensitivity_extras as rse  # carga las corridas guardadas; no corre su main()
from la1.stats import welch_t_clusters

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
SI_TABLES = HERE / "manuscrito" / "SI" / "tables"
OPTS = rse.OPTS
FAMS = ("HEN", "STHE", "COLUMN", "REACTOR", "FLASH", "BATCH")
LABELS = (("stored", "Main configuration"), ("tol_1e-03_primary", "Ties at $10^{-3}$"),
          ("tol_1e-02_primary", "Ties at $10^{-2}$"), ("pso_reflect", "PSO reflection"),
          ("pso_reflect_both", "PSO reflection, both suites"), ("cmaes_stds", "CMA-ES per-variable step"),
          ("cmaes_norm", "CMA-ES unit scale"), ("cmaes_norm_both", "CMA-ES unit scale, both suites"),
          ("joint", "Both changes"), ("joint_both", "Both changes, both suites"),
          ("hen_saturating", "HEN saturating encoding"))


def contrasts(Wp: pd.DataFrame, Wb: pd.DataFrame) -> dict:
    cp = Wp.index.str.split("_v").str[0]
    cb = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    out = {}
    for o in OPTS:
        w = welch_t_clusters(pd.Series(Wp[o].values, index=cp).groupby(level=0).mean().values,
                             pd.Series(Wb[o].values, index=cb).groupby(level=0).mean().values)
        out[o] = {"diff": float(w["diff"]), "p": float(w["p"]) if np.isfinite(w["p"]) else 1.0}
    hp = rse.holm({o: out[o]["p"] for o in OPTS})
    for o in OPTS:
        out[o]["p_holm7"] = hp[o]
    return out


def family_wins(Wp: pd.DataFrame) -> dict:
    fam = pd.Index([rse.family_of(i) for i in Wp.index])
    s = Wp.groupby(fam).sum()
    return {o: {f: float(s.loc[f, o]) for f in FAMS} for o in OPTS}


def fp(p: float) -> str:
    """p con tres decimales, como en la Tabla 2."""
    assert p >= 0.0005
    return f"{p:.3f}"


def write_tables(A: dict) -> None:
    head = "% Generada por run_win_concentration.py desde results/v3/win_concentration.json\n"
    rows, fams = [], []
    for k, lab in LABELS:
        a = A[k]
        cells = [lab]
        for o in ("CMA-ES", "DE", "GA"):
            c = a["contrast"][o]
            cells += [f"{100 * a['share_process'][o]:.1f}", f"{100 * a['share_bbob'][o]:.1f}",
                      fp(c["p"]), fp(c["p_holm7"])]
        rows.append(" & ".join(cells) + r" \\")
        if "wins_by_family" in a:
            f = a["wins_by_family"]["DE"]
            fams.append(" & ".join([lab] + [f"{f[x]:g}" for x in FAMS] + [f"{sum(f.values()):.0f}",
                        f"{100 * a['share_process_outside_FLASH']['DE']:.1f}",
                        f"{100 * a['share_bbob']['DE']:.1f}"]) + r" \\")
    (SI_TABLES / "win_contrasts.tex").write_text(
        head + "\\begin{tabular}{lrrrrrrrrrrrr}\n\\toprule\n"
        " & \\multicolumn{4}{c}{CMA-ES} & \\multicolumn{4}{c}{DE} & \\multicolumn{4}{c}{GA} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\n"
        "Analysis" + " & proc. & BBOB & $p$ & Holm" * 3 + " \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    (SI_TABLES / "win_families.tex").write_text(
        head + "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
        " & \\multicolumn{7}{c}{DE wins} & \\multicolumn{2}{c}{DE share (\\%)} \\\\\n"
        "\\cmidrule(lr){2-8}\\cmidrule(lr){9-10}\n"
        "Analysis & " + " & ".join(FAMS) + " & all & outside FLASH & BBOB \\\\\n\\midrule\n"
        + "\n".join(fams) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def main() -> None:
    X = json.loads((V3 / "sensitivity_extras.json").read_text())["readings"]
    T = json.loads((V3 / "sens_tie_tolerance.json").read_text())["readings"]
    H = json.loads((V3 / "hen_fixed_charge.json").read_text())["suite_reading"]
    frames = {k: (v[0], v[1]) for k, v in rse.READINGS.items()}
    sat = rse.rd(V3 / "hen_saturating_30seeds.csv")[["instance", "optimizer", "seed", "best"]]
    pr_sat = pd.concat([rse.pr[~rse.pr.instance.isin(set(sat.instance))], sat], ignore_index=True)
    frames["hen_saturating"] = (pr_sat, rse.bb)

    out = {"script": "run_win_concentration.py", "date": "2026-11-24",
           "role": "descriptivo, añadido tras los resultados principales; sin criterio",
           "analyses": {}}
    for k, (df_p, df_b) in frames.items():
        Wp, Wb = rse.frac_wins(rse.medians(df_p)), rse.frac_wins(rse.medians(df_b))
        assert len(Wp) == 164 and len(Wb) == 1080, k
        if k == "hen_saturating":
            c = contrasts(Wp, Wb)
            assert abs(c["PSO"]["p"] - H["welch_pso"]["p"]) < 1e-12
            assert abs(c["CMA-ES"]["p"] - H["welch_cmaes"]["p"]) < 1e-12
        else:
            c = {o: {kk: X[k]["welch"][o][kk] for kk in ("diff", "p", "p_holm7")} for o in OPTS}
            c2 = contrasts(Wp, Wb)
            assert all(abs(c[o]["p"] - c2[o]["p"]) < 1e-12 for o in OPTS), k
        fw = family_wins(Wp)
        out_f = Wp[[rse.family_of(i) != "FLASH" for i in Wp.index]]
        out["analyses"][k] = {
            "contrast": c, "wins_by_family": fw,
            "share_process": {o: float(Wp[o].mean()) for o in OPTS},
            "share_bbob": {o: float(Wb[o].mean()) for o in OPTS},
            "share_process_outside_FLASH": {o: float(out_f[o].mean()) for o in OPTS},
            "n_outside_FLASH": int(len(out_f)),
        }
    for k in ("tol_1e-03_primary", "tol_1e-02_primary"):
        w = T[k]["welch_process_minus_bbob"]
        out["analyses"][k] = {
            "contrast": {o: {kk: w[o][kk] for kk in ("diff", "p", "p_holm7")} for o in OPTS},
            "share_process": T[k]["share_process"], "share_bbob": T[k]["share_bbob"]}

    A = out["analyses"]
    assert len(A) == 11, sorted(A)
    summ = {}
    for o in OPTS:
        ps = {k: A[k]["contrast"][o]["p"] for k in A}
        hs = {k: A[k]["contrast"][o]["p_holm7"] for k in A}
        summ[o] = {"p_min": min(ps.values()), "p_max": max(ps.values()),
                   "holm_min": min(hs.values()), "holm_max": max(hs.values()),
                   "analyses_holm_below_0.05": sorted(k for k, v in hs.items() if v < 0.05)}
    out["summary_by_optimizer"] = summ
    below = [k for k in frames if A[k]["share_process_outside_FLASH"]["DE"] < A[k]["share_bbob"]["DE"]]
    out["DE_outside_FLASH_below_BBOB"] = {"analyses": sorted(below), "n_analyses": len(frames)}

    geo = {}
    for fam in ("hen", "sthe", "column", "reactor", "flash", "batch"):
        for inst in importlib.import_module(f"la1.portfolio.{fam}").load_all():
            if "_v" in inst.name:
                continue
            b = np.array(inst.bounds, float)
            r = 0.25 * np.median(b[:, 1] - b[:, 0]) / (b[:, 1] - b[:, 0])
            geo[inst.name] = {"d": int(len(r)), "max": float(r.max()), "min": float(r.min()),
                              "n_vars_at_max": int(np.isclose(r, r.max()).sum()),
                              "n_vars_step_exceeds_range": int((r > 1).sum())}
    out["sigma0_over_width"] = geo
    (V3 / "win_concentration.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                               encoding="utf-8")
    write_tables(A)
    for k, a in A.items():
        fw = a.get("wins_by_family", {}).get("DE")
        print(f"{k:20s} DE p={a['contrast']['DE']['p']:.3f} Holm={a['contrast']['DE']['p_holm7']:.3f} "
              f"GA Holm={a['contrast']['GA']['p_holm7']:.3f} "
              + (f"DE FLASH={fw['FLASH']:g} STHE={fw['STHE']:g} total={sum(fw.values()):g} "
                 f"fuera de FLASH={100 * a['share_process_outside_FLASH']['DE']:.1f}" if fw else ""))
    print({o: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in s.items()}
           for o, s in summ.items() if o in ("PSO", "CMA-ES", "DE", "GA")})
    print(out["DE_outside_FLASH_below_BBOB"])
    print({k: v for k, v in geo.items() if v["n_vars_step_exceeds_range"] or k.startswith("COL_EASY")})


if __name__ == "__main__":
    main()
