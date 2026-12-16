"""Perfiles de desempeno de las medianas por suite y configuracion (anadido el 2026-11-21).

MOTIVO
------
La cuota de victorias cuenta solo primeros lugares bajo la regla numerica de empate
(1e-9 relativo). La sensibilidad de empates (run_sens_tie_tolerance.py) mostro que la
cuota de CMA-ES en proceso baja de 49.4 % a 31.6 % con empates a 1e-2, y el perfil de
cuatro tolerancias del SI (tolerance_profile_stored de sensitivity_extras.json) que la
mediana de PSO queda a menos de 10 % de la mejor en 96.3 % de las instancias de proceso.
Ese continuo se muestra como perfil de desempeno (Dolan y More, 2002) por suite y
configuracion. Este script lo calcula desde las mismas medianas de 30 semillas que
definen las cuotas; no vuelve a correr optimizadores. Es un analisis anadido despues de
conocer los resultados principales y el perfil de cuatro tolerancias; ninguna de sus
cifras es confirmatoria.

LO QUE YA SE CONOCIA AL ESCRIBIR ESTE ENCABEZADO
------------------------------------------------
- Proceso, configuracion principal, fracciones de las seis a 1e-9, 1e-3, 1e-2 y 1e-1
  (SI/tables/sens_tolerance.tex); por ejemplo PSO 17.7/20.1/42.7/96.3 y CMA-ES
  49.4/53.7/56.1/75.6.
- Que 22.5 de las 28.5 victorias de PSO son redes (M2) y que en las dos redes grandes la
  ventaja de PSO con proyeccion viene del cargo fijo por intercambiador (seccion 4.3).
- NO se conocian: el perfil continuo, el perfil con los dos cambios, el perfil de BBOB con
  la precision como medida, el desglose por familia a 1e-1 ni las pruebas P1-P3.

DEFINICIONES (fijadas antes de calcular)
----------------------------------------
m_ps: mediana de las 30 semillas del mejor valor final del optimizador s en la instancia p
(las mismas medianas de las cuotas). m_p: minimo de m_ps sobre los siete optimizadores.
Exceso relativo r_ps:
- Proceso (todos los objetivos son costos): r_ps = (m_ps - m_p) / |m_p|, la misma regla que
  tied_proc de run_sens_tie_tolerance.py.
- BBOB (el desplazamiento f_opt de cada funcion es arbitrario, asi que el valor de f no es
  una escala): r_ps = (m_ps - m_p) / max(m_p - f_opt, 1e-8), exceso sobre la precision de
  la mejor mediana con el piso 1e-8 de COCO; la misma regla que tied_bbob, lectura primaria
  de run_sens_tie_tolerance.py. f_opt de ioh (problem.optimum.y, bbob_fopt de ese script).
- En ambas suites, r_ps = 0 si m_ps empata con m_p bajo la regla numerica de las cuotas,
  m_ps - m_p <= 1e-9 * max(1, |m_p|). Asi el perfil en eps -> 0 cuenta las instancias en
  que s empata con la mejor mediana, con credito completo (primera columna de la tabla).
Perfil: rho_s(eps) = fraccion de instancias de la suite con r_ps <= eps.
Malla: eps = 10^(k/20), k entero de -180 a 240 (de 1e-9 a 1e12, 20 puntos por decada).
Configuraciones: "stored" (corridas principales) y "joint_both" (PSO con reflexion y
CMA-ES en escala unitaria en ambas suites), lecturas de run_sensitivity_extras.py; son
las de los paneles (a) y (b) de la Figura de cuotas.

PRUEBAS DECLARADAS ANTES DE CALCULARLAS
---------------------------------------
Tolerancia practica eps = 0.1 en la suite de proceso. Para cada caso base c (19),
q_sc = fraccion de sus instancias con r_ps <= 0.1, y d_c = q_PSO,c - q_CMA-ES,c.
Prueba: Wilcoxon de rangos con signo, dos colas, sobre los d_c no nulos
(zero_method="wilcox"), con distribucion exacta por enumeracion de los 2^n signos y rangos
medios; scipy 1.10 con method="exact" supone rangos sin empates y los d_c son fracciones
que pueden empatar. Se reportan tambien la prueba de signos, la correlacion biserial de
rangos pareada (T+ - T-)/(T+ + T-) como tamano del efecto y la media de d_c con IC
percentil 95 % por bootstrap de casos base (B = 2000, numpy default_rng(20260801), el
procedimiento de run_scaling_clusters.py).
P1. Configuracion principal, 19 casos base. Criterio: PSO queda a menos de eps de la mejor
    mediana en mas casos base que CMA-ES si p < 0.05 y la mediana de los d_c no nulos > 0.
P2. Lo mismo sin los tres casos base de HEN (16 casos), porque en las redes la ventaja de
    PSO viene del cargo fijo. Mismo criterio. Si P1 pasa y P2 no, el texto dira que la
    ventaja practica de PSO depende de las redes.
P3. P1 en la configuracion con los dos cambios (joint_both). Mismo criterio.
Las tres son lecturas de una misma pregunta y ninguna es confirmatoria; se reporta ademas
el p de Holm sobre las tres, como descriptivo.

DESCRIPTIVOS (sin criterio)
---------------------------
- Fracciones a 1e-9, 1e-3, 1e-2, 1e-1 y 1 de los siete, por suite y configuracion.
- Cruce: menor eps de la malla con rho_PSO > rho_CMA-ES y si PSO sigue por encima (>=)
  hasta eps = 1.
- Desglose por familia a eps = 0.1: instancias de cada familia con r_ps > 0.1.
- Instancias con r_ps > 1e12 (fuera de la malla), por optimizador.

ANADIDO TRAS LA PRIMERA CORRIDA (descriptivo; no toca definiciones, pruebas ni criterios)
----------------------------------------------------------------------------------------
- Cruce exacto: la malla solo ubica el cruce entre dos puntos (1e-1.6 y 1e-1.55 en
  proceso). Se calcula sobre los saltos del perfil de PSO, donde esta el infimo, y se
  comprueba que PSO sigue por encima (>=) en todos los saltos posteriores de ambos.
- BBOB: si el perfil de CMA-ES queda igual o por encima de los otros seis en toda la malla.
- Descomposicion de las instancias de HEN y STHE en que CMA-ES queda a mas de 0.1 en la
  configuracion principal: caso base, duenio de la mejor mediana, si las medianas de
  CMA-ES cambian con los dos cambios (en HEN la escala unitaria es la identidad), cociente
  de la mejor mediana (dos cambios / principal) y exceso de CMA-ES en ambas. La primera
  corrida mostro que en HEN las fallas bajan de 18 a 3 sin que cambien las medianas de
  CMA-ES; este bloque deja esa lectura en el artefacto.

COMPROBACIONES
--------------
- Proceso, configuracion principal: las fracciones a 1e-9, 1e-3, 1e-2 y 1e-1 deben ser
  identicas a tolerance_profile_stored["process"] de sensitivity_extras.json.
- La enumeracion de Wilcoxon debe reproducir el p exacto de scipy en un vector sin empates.

CAMBIO EN LA TABLA DEL SI
-------------------------
El bloque BBOB de SI/tables/sens_tolerance.tex dividia entre |m_p|, que en BBOB incluye el
desplazamiento arbitrario f_opt, de modo que la tolerancia dependia de ese desplazamiento.
Desde el 2026-11-21 la tabla sale de este JSON, con la precision como medida en BBOB, la
misma de la sensibilidad de empates. El bloque de proceso no cambia (comprobacion de
arriba). La lectura anterior de BBOB queda en "bbob_relativo_al_valor", solo como registro.

Salida: results/v3/performance_profiles.json
Uso:    ~/.venvs/la1/bin/python run_performance_profiles.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import run_sensitivity_extras as rse  # carga las corridas guardadas; no corre su main()
from run_sens_tie_tolerance import COCO_FLOOR, bbob_fopt

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OPTS = rse.OPTS
EXPONENTS = np.arange(-180, 241) / 20.0
GRID = 10.0 ** EXPONENTS
TABLE_EPS = {"1e-09": 1e-9, "0.001": 1e-3, "0.01": 1e-2, "0.1": 1e-1, "1": 1.0}
EPS_PRACTICAL = 0.1
CONFIGS = ("stored", "joint_both")
B = 2000
SEED = 20260801


def excess(med: pd.DataFrame, suite: str, fopt: pd.Series | None = None) -> pd.DataFrame:
    """Exceso relativo r_ps de cada mediana sobre la mejor de la instancia."""
    mp = med.min(axis=1)
    num = med.sub(mp, axis=0)
    tie = num.le(1e-9 * np.maximum(1.0, mp.abs()), axis=0)
    if suite == "process":
        assert (mp > 0).all(), "un objetivo de proceso no es positivo"
        den = mp.abs()
    else:
        prec = mp - fopt.reindex(med.index)
        assert (prec > -1e-9).all(), float(prec.min())
        den = np.maximum(prec, COCO_FLOOR)
    return num.div(den, axis=0).mask(tie, 0.0)


def profile(r: pd.DataFrame) -> dict:
    out = {}
    for s in OPTS:
        v = np.sort(r[s].to_numpy())
        out[s] = (np.searchsorted(v, GRID, side="right") / len(v)).tolist()
    return out


def fractions(r: pd.DataFrame) -> dict:
    return {k: {s: float((r[s] <= e).mean()) for s in OPTS} for k, e in TABLE_EPS.items()}


def crossing(prof: dict) -> dict:
    a, b = np.array(prof["PSO"]), np.array(prof["CMA-ES"])
    idx = np.flatnonzero(a > b)
    if len(idx) == 0:
        return {"eps_primer_cruce": None, "pso_sigue_arriba_hasta_1": None}
    i0 = int(idx[0])
    upto = GRID <= 1.0 + 1e-12
    stays = bool(np.all(a[i0:][upto[i0:]] >= b[i0:][upto[i0:]]))
    return {"eps_primer_cruce": float(GRID[i0]), "exponente": float(EXPONENTS[i0]),
            "pso_sigue_arriba_hasta_1": stays}


def crossing_exact(r: pd.DataFrame) -> dict:
    """Infimo exacto de {eps: rho_PSO(eps) > rho_CMA-ES(eps)}, sobre los saltos de PSO."""
    a, b = np.sort(r["PSO"].to_numpy()), np.sort(r["CMA-ES"].to_numpy())
    n = len(a)

    def rho(v, e):
        return np.searchsorted(v, e, side="right") / n

    cand = np.unique(a)
    hit = [c for c in cand if rho(a, c) > rho(b, c)]
    if not hit:
        return {"eps": None}
    c0 = float(hit[0])
    later = np.unique(np.concatenate([a, b]))
    later = later[later >= c0]
    return {"eps": c0, "rho_PSO": float(rho(a, c0)), "rho_CMA-ES": float(rho(b, c0)),
            "pso_sigue_arriba": bool(np.all(rho(a, later) >= rho(b, later)))}


def cma_on_top(prof: dict) -> bool:
    c = np.array(prof["CMA-ES"])
    return bool(all(np.all(c >= np.array(prof[s])) for s in OPTS if s != "CMA-ES"))


def miss_decomposition(m0: pd.DataFrame, m1: pd.DataFrame, r0: pd.DataFrame,
                       r1: pd.DataFrame) -> dict:
    """Fallas de CMA-ES (r > 0.1) de HEN y STHE en la configuracion principal."""
    out = {}
    for fam in ("HEN", "STHE"):
        idx = [i for i in r0.index if rse.family_of(i) == fam and r0.loc[i, "CMA-ES"] > EPS_PRACTICAL]
        own0 = m0.loc[idx].idxmin(axis=1).value_counts()
        own1 = m1.loc[idx].idxmin(axis=1).value_counts()
        out[fam] = {
            "n_fallas_principal": len(idx),
            "n_fallas_dos_cambios": int(sum(1 for i in r1.index if rse.family_of(i) == fam
                                            and r1.loc[i, "CMA-ES"] > EPS_PRACTICAL)),
            "casos_base": sorted({i.split("_v")[0] for i in idx}),
            "duenio_mejor_mediana_principal": {k: int(v) for k, v in own0.items()},
            "duenio_mejor_mediana_dos_cambios": {k: int(v) for k, v in own1.items()},
            "max_abs_cambio_mediana_CMA-ES": float((m1.loc[idx, "CMA-ES"]
                                                    - m0.loc[idx, "CMA-ES"]).abs().max()),
            "mediana_cociente_mediana_CMA-ES": float((m1.loc[idx, "CMA-ES"]
                                                      / m0.loc[idx, "CMA-ES"]).median()),
            "mediana_cociente_mejor_mediana": float((m1.loc[idx].min(axis=1)
                                                     / m0.loc[idx].min(axis=1)).median()),
            "mediana_exceso_CMA-ES_principal": float(r0.loc[idx, "CMA-ES"].median()),
            "mediana_exceso_CMA-ES_dos_cambios": float(r1.loc[idx, "CMA-ES"].median()),
        }
    return out


def wilcoxon_enum(d) -> dict:
    """Wilcoxon de rangos con signo, dos colas, exacto por enumeracion (rangos medios)."""
    d = np.asarray(d, float)
    nz = d[d != 0]
    n = len(nz)
    if n == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "p": None}
    ranks = sps.rankdata(np.abs(nz))
    tot = ranks.sum()
    t_plus = float(ranks[nz > 0].sum())
    codes = np.arange(2 ** n, dtype=np.int64)
    T = np.zeros(2 ** n)
    for j in range(n):
        T += ((codes >> j) & 1) * ranks[j]
    E = tot / 2.0
    p = float(np.mean(np.abs(T - E) >= abs(t_plus - E) - 1e-9))
    return {"n": int(len(d)), "n_nonzero": n, "up": int((nz > 0).sum()),
            "down": int((nz < 0).sum()), "median_nonzero": float(np.median(nz)),
            "T_plus": t_plus, "T_minus": float(tot - t_plus),
            "rank_biserial": float((2 * t_plus - tot) / tot), "p": p,
            "empates_en_abs": bool(len(np.unique(np.abs(nz))) < n)}


def sign_test(d) -> dict:
    d = np.asarray(d, float)
    up, down = int((d > 0).sum()), int((d < 0).sum())
    p = float(sps.binomtest(up, up + down, 0.5).pvalue) if up + down else None
    return {"up": up, "down": down, "p": p}


def boot_mean(x) -> dict:
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    means = [rng.choice(x, size=len(x), replace=True).mean() for _ in range(B)]
    return {"mean": float(x.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def holm(ps: dict) -> dict:
    order = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, p) in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p))
        out[k] = run
    return out


def practical_test(r: pd.DataFrame, keep=None) -> dict:
    base = r.index.str.split("_v").str[0]
    q = (r <= EPS_PRACTICAL).groupby(base).mean()
    if keep is not None:
        q = q.loc[[c for c in q.index if keep(c)]]
    d = (q["PSO"] - q["CMA-ES"]).sort_index()
    w = wilcoxon_enum(d)
    return {"n_casos_base": int(len(d)), "d_por_caso_base": {c: float(v) for c, v in d.items()},
            "q_PSO": {c: float(v) for c, v in q["PSO"].items()},
            "q_CMA-ES": {c: float(v) for c, v in q["CMA-ES"].items()},
            "wilcoxon": w, "signos": sign_test(d), "bootstrap_media_d": boot_mean(d),
            "criterio_cumplido": bool(w["p"] is not None and w["p"] < 0.05
                                      and w["median_nonzero"] > 0)}


def family_beyond(r: pd.DataFrame) -> dict:
    fam = r.index.map(rse.family_of)
    out = {}
    for f in sorted(set(fam)):
        rf = r[fam == f]
        out[f] = {"n": int(len(rf)), **{s: int((rf[s] > EPS_PRACTICAL).sum()) for s in OPTS}}
    return out


def self_check_wilcoxon() -> None:
    x = np.array([0.9, -0.2, 0.5, 1.3, -0.7, 2.2, 0.4, 1.1, -1.6, 0.8])
    ref = sps.wilcoxon(x, zero_method="wilcox", alternative="two-sided", method="exact").pvalue
    got = wilcoxon_enum(x)["p"]
    assert abs(ref - got) < 1e-12, (ref, got)


def main() -> None:
    self_check_wilcoxon()
    med_b0 = rse.medians(rse.READINGS["stored"][1])
    fopt = bbob_fopt(med_b0.index)
    out = {"fecha": "2026-11-21", "script": "run_performance_profiles.py",
           "eps_exponentes": EXPONENTS.tolist(), "configuraciones": {}}
    R, M = {}, {}
    for cfg in CONFIGS:
        pr, bb, desc = rse.READINGS[cfg]
        M[cfg] = rse.medians(pr)
        rp = excess(M[cfg], "process")
        rb = excess(rse.medians(bb), "bbob", fopt)
        R[cfg] = (rp, rb)
        block = {"descripcion": desc}
        for suite, r in (("process", rp), ("bbob", rb)):
            prof = profile(r)
            block[suite] = {"n_instancias": int(len(r)), "perfil": prof,
                            "fracciones": fractions(r), "cruce_PSO_sobre_CMA-ES": crossing(prof),
                            "cruce_exacto": crossing_exact(r),
                            "CMA-ES_igual_o_arriba_en_toda_la_malla": cma_on_top(prof),
                            "fuera_de_malla": {s: int((r[s] > GRID[-1]).sum()) for s in OPTS}}
        block["process"]["familia_mas_de_0.1"] = family_beyond(rp)
        out["configuraciones"][cfg] = block
    out["fallas_CMA-ES_HEN_STHE"] = miss_decomposition(M["stored"], M["joint_both"],
                                                       R["stored"][0], R["joint_both"][0])

    # Comprobacion: el bloque de proceso reproduce la tabla publicada del SI.
    old = json.loads((V3 / "sensitivity_extras.json").read_text())["tolerance_profile_stored"]
    new = out["configuraciones"]["stored"]["process"]["fracciones"]
    for k in ("1e-09", "0.001", "0.01", "0.1"):
        for s in OPTS:
            assert new[k][s] == old["process"][k][s], (k, s, new[k][s], old["process"][k][s])
    out["comprobacion_tabla_proceso"] = True
    out["bbob_relativo_al_valor"] = old["bbob"]

    rp0, _ = R["stored"]
    rp1, _ = R["joint_both"]
    tests = {"P1": practical_test(rp0),
             "P2": practical_test(rp0, keep=lambda c: rse.family_of(c) != "HEN"),
             "P3": practical_test(rp1)}
    out["pruebas"] = tests
    out["holm_P1_P3"] = holm({k: v["wilcoxon"]["p"] for k, v in tests.items()})
    out["criterios"] = {k: v["criterio_cumplido"] for k, v in tests.items()}

    (V3 / "performance_profiles.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for cfg in CONFIGS:
        for suite in ("process", "bbob"):
            b = out["configuraciones"][cfg][suite]
            print(cfg, suite, {k: {s: round(100 * v, 1) for s, v in d.items()}
                               for k, d in b["fracciones"].items()})
            print("   cruce:", b["cruce_PSO_sobre_CMA-ES"], " exacto:", b["cruce_exacto"],
                  " CMA-ES arriba:", b["CMA-ES_igual_o_arriba_en_toda_la_malla"],
                  " fuera:", b["fuera_de_malla"])
        print("   familia >0.1:", out["configuraciones"][cfg]["process"]["familia_mas_de_0.1"])
    print("fallas CMA-ES:", json.dumps(out["fallas_CMA-ES_HEN_STHE"], ensure_ascii=False))
    for k, v in tests.items():
        print(k, v["n_casos_base"], v["wilcoxon"], v["signos"], v["bootstrap_media_d"],
              "criterio:", v["criterio_cumplido"])
    print("Holm:", out["holm_P1_P3"])
    print("-> results/v3/performance_profiles.json")


if __name__ == "__main__":
    main()
