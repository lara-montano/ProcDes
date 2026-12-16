"""Efecto de la escala unitaria de CMA-ES por caso base (añadido el 2026-11-21).

MOTIVO
------
La unica incertidumbre que el manuscrito daba para el efecto de correr CMA-ES en escala
unitaria era un bootstrap de semillas sobre la cuota (56 % a 64 %), que ignora que las
instancias vienen en clusters (casos base). Esta lectura mide el efecto con el caso base
como unidad, igual que el resto del articulo. Es una lectura adicional de la quinta
sensibilidad (run_cmaes_normalized.py), añadida despues de conocer los resultados
principales; no vuelve a correr optimizadores.

CRITERIOS (escritos el 2026-11-21 antes de la primera corrida de esta lectura)
------------------------------------------------------------------------------
C1. El efecto sobre la cuota de victorias se generaliza mas alla de STHE si el Wilcoxon
    de rangos con signo (dos colas, exacto, zero_method="wilcox") sobre los cambios dW_c
    de los 15 casos base fuera de STHE da p < 0.05 con mediana de los dW_c no nulos mayor
    que cero.
C2. La escala mejora el desempeño propio de CMA-ES mas alla de STHE si el mismo Wilcoxon
    sobre el cambio de brecha de esos 15 casos base da p < 0.05 con mediana negativa
    (negativo = mejora).
Antes de correr ya se conocian el desglose por familia de SI/tables/sens_scaling.tex
(15 de las 20 victorias nuevas en STHE) y el Wilcoxon sobre la brecha de los 19 casos
(exploratory_cluster_gap_change de results/v3/cmaes_normalized.json).

DEFINICIONES
------------
dW_c: cambio en la media, sobre las instancias del caso base c, de la fraccion de victoria
de CMA-ES (regla de empates del articulo: frac_wins, tolerancia relativa 1e-9) al sustituir
las corridas guardadas de CMA-ES por las de escala unitaria y dejar los otros seis
optimizadores como estan. Lecturas "stored" y "cmaes_norm" de run_sensitivity_extras.py.
Cambio de brecha: media por caso base del cambio en la brecha relativa de la mediana de
CMA-ES (by_cluster de exploratory_cluster_gap_change, run_cmaes_normalized.py --analyze).
BBOB: dW por funcion con CMA-ES en escala unitaria en ambas suites ("cmaes_norm_both").
Descriptivos: Wilcoxon y prueba de signos sobre los 19 casos, IC percentil 95 % por
bootstrap de casos base de la media de dW (B = 2000, numpy default_rng(20260801)).

Salida: results/v3/scaling_clusters.json y manuscrito/SI/tables/sens_scaling_clusters.tex
Uso:    ~/.venvs/la1/bin/python run_scaling_clusters.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

import run_sensitivity_extras as rse  # carga las corridas guardadas; no corre su main()

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
SI_TABLE = HERE / "manuscrito" / "SI" / "tables" / "sens_scaling_clusters.tex"
B = 2000
SEED = 20260801


def cluster_share(df, suite):
    W = rse.frac_wins(rse.medians(df))["CMA-ES"]
    if suite == "process":
        clus = W.index.str.split("_v").str[0]
    else:
        clus = W.index.str.extract(r"BBOB_(f\d+)_", expand=False).values
    return W.groupby(clus).mean(), W


def wilcoxon(x):
    x = np.asarray(x, float)
    nz = x[x != 0]
    if len(nz) == 0:
        return {"n": int(len(x)), "n_nonzero": 0, "p": None}
    r = sps.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact")
    return {"n": int(len(x)), "n_nonzero": int(len(nz)), "up": int((nz > 0).sum()),
            "down": int((nz < 0).sum()), "median_nonzero": float(np.median(nz)),
            "W": float(r.statistic), "p": float(r.pvalue)}


def sign_test(x):
    x = np.asarray(x, float)
    up, down = int((x > 0).sum()), int((x < 0).sum())
    p = float(sps.binomtest(up, up + down, 0.5).pvalue) if up + down else None
    return {"up": up, "down": down, "p": p}


def boot_mean(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    means = [rng.choice(x, size=len(x), replace=True).mean() for _ in range(B)]
    return {"mean": float(x.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def sci(v):
    if v == 0:
        return "$0$"
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def write_table(rows):
    lines = [r"% Generada por run_scaling_clusters.py desde results/v3/scaling_clusters.json",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{CMA-ES share (\%)} & & \\",
             r"\cmidrule(lr){4-5}",
             r"Base case & Family & Instances & stored & unit scale & Wins gained & Gap change \\",
             r"\midrule"]
    for c, v in rows.items():
        name = c.replace("_", r"\_")
        mark = "$^a$" if c == "COL_HARD" else ""
        lines.append(f"{name} & {v['familia']} & {v['instancias']} & {100*v['W_guardado']:.1f} & "
                     f"{100*v['W_escala_unitaria']:.1f} & {v['victorias_ganadas']:+g} & "
                     f"{sci(v['cambio_brecha'])}{mark} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    SI_TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    pr_stored, bb_stored, _ = rse.READINGS["stored"]
    pr_norm, _, _ = rse.READINGS["cmaes_norm"]
    _, bb_norm, _ = rse.READINGS["cmaes_norm_both"]

    s0, W0 = cluster_share(pr_stored, "process")
    s1, W1 = cluster_share(pr_norm, "process")
    dW = (s1 - s0).sort_index()
    clus = W0.index.str.split("_v").str[0]
    gained = (W1 - W0).groupby(clus).sum()
    n_inst = W0.groupby(clus).size()
    fam = {c: rse.family_of(c) for c in dW.index}
    non_sthe = [c for c in dW.index if fam[c] != "STHE"]

    # Reproduce las cifras ya publicadas de la lectura de escala unitaria.
    assert round(W0.sum()) == 81 and round(W1.sum()) == 101, (W0.sum(), W1.sum())
    assert abs(sum(gained[c] for c in dW.index if fam[c] == "STHE") - 15) < 1e-9

    gap = json.loads((V3 / "cmaes_normalized.json").read_text())[
        "exploratory_cluster_gap_change"]["CMA-ES-norm"]["by_cluster"]

    b0, _ = cluster_share(bb_stored, "bbob")
    b1, _ = cluster_share(bb_norm, "bbob")
    dB = (b1 - b0).sort_index()

    rows = {c: {"familia": fam[c], "instancias": int(n_inst[c]), "W_guardado": float(s0[c]),
                "W_escala_unitaria": float(s1[c]), "dW": float(dW[c]),
                "victorias_ganadas": float(gained[c]), "cambio_brecha": float(gap[c])}
            for c in dW.index}
    order = sorted(rows, key=lambda c: (-rows[c]["victorias_ganadas"], c))
    top2 = order[:2]
    out = {
        "fecha": "2026-11-21",
        "wins_stored": float(W0.sum()), "wins_unit_scale": float(W1.sum()),
        "wins_gained_total": float(W1.sum() - W0.sum()),
        "top2_base_cases": top2,
        "top2_wins_gained": float(sum(rows[c]["victorias_ganadas"] for c in top2)),
        "por_caso_base": rows,
        "por_familia": {f: {"media_dW": float(np.mean([dW[c] for c in dW.index if fam[c] == f])),
                            "victorias_ganadas": float(sum(gained[c] for c in dW.index if fam[c] == f))}
                        for f in sorted(set(fam.values()))},
        "cuota": {"wilcoxon_19": wilcoxon(dW), "signos_19": sign_test(dW),
                  "C1_wilcoxon_sin_STHE": wilcoxon(dW[non_sthe]),
                  "max_victorias_por_caso_fuera_de_STHE": float(max(abs(gained[c]) for c in non_sthe)),
                  "bootstrap_media_dW_19": boot_mean(dW),
                  "bootstrap_media_dW_sin_STHE": boot_mean(dW[non_sthe])},
        "brecha": {"C2_wilcoxon_sin_STHE": wilcoxon([gap[c] for c in non_sthe])},
        "bbob": {"share_stored": float(b0.mean()), "share_unit_scale": float(b1.mean()),
                 "wilcoxon_24": wilcoxon(dB), "signos_24": sign_test(dB),
                 "bootstrap_media_dW_24": boot_mean(dB)},
    }
    c1, c2 = out["cuota"]["C1_wilcoxon_sin_STHE"], out["brecha"]["C2_wilcoxon_sin_STHE"]
    out["criterios"] = {
        "C1": bool(c1["p"] is not None and c1["p"] < 0.05 and c1["median_nonzero"] > 0),
        "C2": bool(c2["p"] is not None and c2["p"] < 0.05 and c2["median_nonzero"] < 0),
    }
    (V3 / "scaling_clusters.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    write_table(rows)
    print(json.dumps({k: out[k] for k in ("wins_stored", "wins_unit_scale", "top2_base_cases",
                                          "top2_wins_gained", "criterios")}, ensure_ascii=False))
    print("C1:", c1, "\nC2:", c2, "\n19:", out["cuota"]["wilcoxon_19"])


if __name__ == "__main__":
    main()
