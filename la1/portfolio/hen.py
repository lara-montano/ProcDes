"""Redes de intercambio de calor como caja negra continua.

POR QUE ESTE MODULO EXISTE
--------------------------
`2026_X1_conformal_DRO/code/det_hens.py` construye un MILP de Pyomo: un modelo
que un solver resuelve, no una funcion f: R^d -> R que se pueda muestrear. LA1
necesita lo segundo. Este modulo escribe ese evaluador reusando los MISMOS datos
de caso (`case_studies.get_case`), de modo que la instancia es comparable con el
resto del corpus del autor.

DECISION DE MODELADO (hay que defenderla en el paper)
-----------------------------------------------------
Superestructura secuencial por etapas con distribucion de cargas termicas (heat
load distribution), la formulacion habitual cuando una HEN se resuelve con
metaheuristicas. Cada corriente atraviesa sus matches en un orden fijo, llevando
su temperatura corriente; no hay divisiones de flujo. El vector de diseno es

    x in [0,1]^(nH*nC*K),   q[i,j,k] = x * q_max(i,j,k)

donde q_max es el minimo entre el duty que le queda a cada corriente y el maximo
termodinamico del match a contracorriente,

    q_max_termo = (Th_i - Tc_j) * min(FCp_h_i, FCp_c_j).

Esa cota es la decision central: **acota por factibilidad termodinamica (cruce
imposible) pero NO por DTmin**. Asi el objetivo siempre existe y las violaciones
de acercamiento minimo siguen siendo visibles como restriccion penalizada, que es
la restriccion de ingenieria real.

Version descartada el 2026-07-24: acotar solo por duty remanente, dejando el
cruce como restriccion oculta. Se implemento y se midio — produce 98-100 % de
puntos sin objetivo bajo muestreo uniforme (2H2C: 503/512; 3H3C y 5H5C: 512/512).
Una instancia asi no admite analisis de paisaje: no hay puntos viables sobre los
que calcular features. El dato queda registrado porque es reportable: la
formulacion sin reparacion es inservible para muestreo uniforme, y esa es una de
las razones por las que la literatura metaheuristica de HEN repara.

Propiedad conocida de esta codificacion: **es dependiente del orden** en que se
recorren los matches. El orden se fija (k, luego i, luego j) y se declara. Dos x
distintos pueden dar la misma red, es decir el mapeo no es inyectivo; eso induce
neutralidad en el paisaje, que es justamente el tipo de propiedad que LA1 mide.

El paisaje que se caracteriza es el de ESTA formulacion, no el del MILP de
`det_hens.py`. Es una distincion que el paper debe hacer explicita: la
implementacion moldea el paisaje, y ese es uno de los hallazgos, no un defecto.

VALIDACION CONTRA EL MILP (2026-07-24)
--------------------------------------
Se resolvio el MILP de X1 con HiGHS sobre los mismos datos y se comparo contra el
mejor punto de un Sobol de 4096, contando solo puntos que NO violan DTmin:

    caso    MILP (Yee-Grossmann)   mejor muestreado sin violacion
    2H2C            764 520                 555 810
    3H3C             62 752                 119 600
    5H5C            169 939 (subopt.)       497 600

En 2H2C el muestreo encuentra disenos MAS BARATOS que el optimo del MILP. No es
un error del evaluador: es la consecuencia esperable de que este modelo arregla
los intercambiadores **en serie**, mientras que la superestructura de
Yee-Grossmann supone mezcla isotermica dentro de cada etapa, que es una
aproximacion conservadora. Una disposicion en serie aprovecha mejor las fuerzas
impulsoras. En d=27 y d=75 el muestreo queda muy por encima del optimo, como
corresponde a la dimension.

Conclusion operativa: estas instancias NO son "el MILP de X1 muestreado". Son la
formulacion secuencial de la misma red, con los mismos datos de corriente y de
costo, y asi hay que citarlas.

MAPEO DE STATUS
---------------
OK           todos los acercamientos cumplen DTmin.
SPEC         algun acercamiento por debajo de DTmin: violacion conocida y
             cuantificable, penalizada en el objetivo.
NO_CONVERGE  el objetivo no se pudo calcular (no deberia ocurrir con la cota
             termodinamica activa; se conserva la rama por seguridad numerica).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from ..instance import Status
from .live import LiveInstance

WORKSPACE = Path(__file__).resolve().parents[3]
X1_CODE = WORKSPACE / "_archivado" / "2026_X1_conformal_DRO" / "code"  # archivado 2026-10-29

# La penalizacion se escala por caso: lambda = PENALTY_FACTOR * TAC(x=0), donde
# TAC(x=0) es el costo sin integracion (todo a servicios). Un lambda absoluto no
# sirve: con 1e4 fijo, una violacion completa de DTmin costaba 1.4% del TAC en
# 2H2C y 5% en 3H3C, es decir la region infactible quedaba practicamente sin
# penalizar y el paisaje reportado era el equivocado.
PENALTY_FACTOR = 10.0
EPS_Q = 1e-6          # carga por debajo de la cual el match se considera inactivo
DT_FLOOR = 1e-3       # piso numerico del acercamiento


def _import_cases():
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    for cand in (vendor, X1_CODE):        # vendor primero
        if (cand / "case_studies.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    import case_studies  # type: ignore

    return case_studies


def _chen_lmtd(dt1: float, dt2: float) -> float:
    """Aproximacion de Chen a la LMTD; evita el 0/0 cuando dt1 == dt2."""
    return (dt1 * dt2 * (dt1 + dt2) / 2.0) ** (1.0 / 3.0)


def _evaluate(x: np.ndarray, case: dict, lam: float) -> tuple[float, Status]:
    nH, nC, K = case["nH"], case["nC"], case["K"]
    hot, cold = case["hot_streams"], case["cold_streams"]
    util, costs = case["utilities"], case["costs"]
    U, DTmin = case["U"], case["DTmin"]
    Cf, Ca, beta = costs["Cf"], costs["Ca"], costs.get("beta", 1.0)

    FCp_h = np.array([s["FCp"] for s in hot], float)
    FCp_c = np.array([s["FCp"] for s in cold], float)
    Tin_h = np.array([s["Tin"] for s in hot], float)
    Tout_h = np.array([s["Tout"] for s in hot], float)
    Tin_c = np.array([s["Tin"] for s in cold], float)
    Tout_c = np.array([s["Tout"] for s in cold], float)

    rem_h = FCp_h * (Tin_h - Tout_h)      # duty aun disponible por corriente caliente
    rem_c = FCp_c * (Tout_c - Tin_c)      # duty aun requerido por corriente fria
    Th = Tin_h.copy()                     # temperatura corriente de cada caliente
    Tc = Tin_c.copy()                     # temperatura corriente de cada fria

    tac = 0.0
    violation = 0.0
    status = Status.OK
    idx = 0

    for k in range(K):
        for i in range(nH):
            for j in range(nC):
                frac = float(x[idx])
                idx += 1
                driving = Th[i] - Tc[j]
                if driving <= DT_FLOOR:
                    continue                      # sin fuerza impulsora: no hay match
                q_max = min(rem_h[i], rem_c[j],
                            driving * min(FCp_h[i], FCp_c[j]))
                if q_max <= EPS_Q:
                    continue
                qk = frac * q_max
                if qk <= EPS_Q:
                    continue

                Th_out = Th[i] - qk / FCp_h[i]
                Tc_out = Tc[j] + qk / FCp_c[j]
                dt1 = max(Th[i] - Tc_out, DT_FLOOR)   # extremo caliente
                dt2 = max(Th_out - Tc[j], DT_FLOOR)   # extremo frio

                area = qk / (U * _chen_lmtd(dt1, dt2))
                tac += Cf + Ca * area ** beta
                violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin

                Th[i], Tc[j] = Th_out, Tc_out
                rem_h[i] -= qk
                rem_c[j] -= qk

    # ---- Servicios: el residuo de cada corriente, enfriada/calentada hasta su target
    T_hu_in, T_hu_out = util["hot"]["Tin"], util["hot"]["Tout"]
    T_cu_in, T_cu_out = util["cold"]["Tin"], util["cold"]["Tout"]

    for i in range(nH):
        qcu = max(0.0, rem_h[i])
        if qcu <= EPS_Q:
            continue
        dt1 = max(Th[i] - T_cu_out, DT_FLOOR)
        dt2 = max(Tout_h[i] - T_cu_in, DT_FLOOR)
        area = qcu / (U * _chen_lmtd(dt1, dt2))
        tac += Cf + Ca * area ** beta + costs["Ccu"] * qcu
        violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin

    for j in range(nC):
        qhu = max(0.0, rem_c[j])
        if qhu <= EPS_Q:
            continue
        dt1 = max(T_hu_in - Tout_c[j], DT_FLOOR)
        dt2 = max(T_hu_out - Tc[j], DT_FLOOR)
        area = qhu / (U * _chen_lmtd(dt1, dt2))
        tac += Cf + Ca * area ** beta + costs["Chu"] * qhu
        violation += max(0.0, DTmin - min(dt1, dt2)) / DTmin

    if not math.isfinite(tac):
        return np.nan, Status.NO_CONVERGE
    if violation > 0.0:
        status = Status.SPEC
    return tac + lam * violation, status


def load_hen(short_name: str, penalty_factor: float | None = None) -> LiveInstance:
    """Instancia HEN de caja negra a partir de los datos de caso de X1/HEN_DRO."""
    cs = _import_cases()
    case = cs.get_case(short_name)
    nH, nC, K = case["nH"], case["nC"], case["K"]
    d = nH * nC * K

    # lambda por caso: 10x el costo sin integracion (todo a servicios)
    tac0, _ = _evaluate(np.zeros(d), case, lam=0.0)
    factor = PENALTY_FACTOR if penalty_factor is None else float(penalty_factor)
    lam = factor * float(tac0)

    names = tuple(
        f"q[{case['hot_streams'][i]['name']},{case['cold_streams'][j]['name']},k{k+1}]"
        for k in range(K) for i in range(nH) for j in range(nC)
    )

    return LiveInstance(
        name=f"HEN_{short_name}",
        domain="HEN",
        bounds=np.column_stack([np.zeros(d), np.ones(d)]),
        var_names=names,
        var_types=("cont",) * d,
        source=(f"2026_X1_conformal_DRO/code/case_studies.py::{short_name} "
                f"(datos) + superestructura Yee-Grossmann 1990 con mezcla isotermica; "
                f"codificacion por fraccion de duty remanente, orden (k,i,j); "
                f"lambda={lam:.4g} = {factor:g}x TAC sin integracion"),
        fn=lambda x, _c=case, _l=lam: _evaluate(x, _c, _l),
    )


def load_all(penalty_factor: float | None = None) -> list[LiveInstance]:
    cs = _import_cases()
    return [load_hen(n, penalty_factor) for n in cs.ALL_CASES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
# Se perturban los datos de corriente y los costos, no la formulacion. Cada
# variante es otra planta con la misma estructura de superestructura.
VARIANT_RANGES = {
    "FCp": (0.80, 1.30),      # multiplicativo sobre cada corriente
    "Tin_h": (-10.0, 10.0),   # aditivo, K
    "Tout_h": (-8.0, 8.0),
    "Tin_c": (-10.0, 10.0),
    "Tout_c": (-8.0, 8.0),
    "Ca": (0.70, 1.50),       # coeficiente de costo de area
    "Chu": (0.70, 1.50),
    "Ccu": (0.70, 1.50),
    "DTmin": (0.70, 1.40),
}


def _perturb_hen(base: dict, rng: np.random.Generator) -> dict:
    import copy

    case = copy.deepcopy(base)
    for s in case["hot_streams"]:
        s["FCp"] *= float(rng.uniform(*VARIANT_RANGES["FCp"]))
        s["Tin"] += float(rng.uniform(*VARIANT_RANGES["Tin_h"]))
        s["Tout"] += float(rng.uniform(*VARIANT_RANGES["Tout_h"]))
        s["Tout"] = min(s["Tout"], s["Tin"] - 20.0)     # debe enfriarse de verdad
    for s in case["cold_streams"]:
        s["FCp"] *= float(rng.uniform(*VARIANT_RANGES["FCp"]))
        s["Tin"] += float(rng.uniform(*VARIANT_RANGES["Tin_c"]))
        s["Tout"] += float(rng.uniform(*VARIANT_RANGES["Tout_c"]))
        s["Tout"] = max(s["Tout"], s["Tin"] + 20.0)     # debe calentarse de verdad
    for k in ("Ca", "Chu", "Ccu"):
        case["costs"][k] *= float(rng.uniform(*VARIANT_RANGES[k]))
    case["DTmin"] *= float(rng.uniform(*VARIANT_RANGES["DTmin"]))
    # los servicios deben seguir siendo capaces de cerrar los balances
    hottest_c = max(s["Tout"] for s in case["cold_streams"])
    coldest_h = min(s["Tout"] for s in case["hot_streams"])
    case["utilities"]["hot"]["Tin"] = max(case["utilities"]["hot"]["Tin"],
                                          hottest_c + case["DTmin"] + 5.0)
    case["utilities"]["hot"]["Tout"] = case["utilities"]["hot"]["Tin"]
    case["utilities"]["cold"]["Tin"] = min(case["utilities"]["cold"]["Tin"],
                                           coldest_h - case["DTmin"] - 5.0)
    case["utilities"]["cold"]["Tout"] = case["utilities"]["cold"]["Tin"] + 20.0
    return case


def load_hen_variant(short_name: str, variant: int) -> LiveInstance:
    from ..variants import seed_for

    cs = _import_cases()
    base = cs.get_case(short_name)
    rng = np.random.default_rng(
        seed_for("HEN", list(cs.ALL_CASES).index(short_name), variant))
    case = _perturb_hen(base, rng)
    nH, nC, K = case["nH"], case["nC"], case["K"]
    d = nH * nC * K

    tac0, _ = _evaluate(np.zeros(d), case, lam=0.0)
    lam = PENALTY_FACTOR * float(tac0)
    names = tuple(
        f"q[{case['hot_streams'][i]['name']},{case['cold_streams'][j]['name']},k{k+1}]"
        for k in range(K) for i in range(nH) for j in range(nC))

    return LiveInstance(
        name=f"HEN_{short_name}_v{variant:02d}", domain="HEN",
        bounds=np.column_stack([np.zeros(d), np.ones(d)]),
        var_names=names, var_types=("cont",) * d,
        source=(f"variante {variant} de {short_name}: corrientes y costos perturbados, "
                f"DTmin={case['DTmin']:.2f} K; lambda={lam:.4g}"),
        fn=lambda x, _c=case, _l=lam: _evaluate(x, _c, _l))


def load_variants(n_per_case: int = 8) -> tuple[list[LiveInstance], list[str]]:
    from ..variants import filter_degenerate

    cs = _import_cases()
    cand = []
    for name in cs.ALL_CASES:
        for v in range(n_per_case):
            try:
                cand.append(load_hen_variant(name, v))
            except Exception:
                continue
    return filter_degenerate(cand)


# ==============================================================================
# Codificacion B: consistente con la superestructura por etapas de Yee-Grossmann
# ==============================================================================
# POR QUE EXISTE
# --------------
# La codificacion secuencial de arriba (codificacion A) coloca los
# intercambiadores EN SERIE, lo que no es la superestructura de Yee-Grossmann. La
# consecuencia se midio el 2026-07-24: en 2H2C el muestreo encontraba disenos mas
# baratos (555 810) que el optimo del MILP (764 520). No era un bug, era otro
# problema — pero obligaba a defender con un argumento fisico algo que deberia ser
# una cota verificable.
#
# Esta codificacion respeta la superestructura por etapas con mezcla isotermica:
# cada punto muestreado es una solucion FACTIBLE del mismo modelo que el MILP
# resuelve, luego
#
#     TAC(x) >= optimo del MILP    para todo x
#
# y eso se comprueba solo (ver `audit_reproducibility.py`). Deja de ser una
# explicacion plausible y pasa a ser una garantia.
#
# REPARACION EN LUGAR DE PENALIZACION
# -----------------------------------
# Las cargas se asignan como fraccion del duty remanente y luego se escalan por un
# factor comun alpha, hallado por biseccion, hasta que TODOS los acercamientos
# (proceso-proceso y de servicios) cumplen DTmin. Es una proyeccion sobre la
# region factible: al reducir alpha las temperaturas tienden a las de entrada y
# los acercamientos crecen monotonamente, asi que la biseccion converge.
#
# Esto la convierte en una codificacion BASADA EN REPARACION, frente a la
# codificacion A que es BASADA EN PENALIZACION. Las dos son practica estandar en
# optimizacion con restricciones, y comparar sus paisajes es justamente el
# experimento de la Seccion "la implementacion moldea el paisaje".
#
# Consecuencia esperada: aqui no hay status SPEC (factible por construccion).

REPAIR_ITERS = 40


def _yg_cascade(q: np.ndarray, case: dict):
    """Temperaturas de etapa de Yee-Grossmann dadas las cargas q[i,j,k]."""
    nH, nC, K = case["nH"], case["nC"], case["K"]
    FCp_h = np.array([s["FCp"] for s in case["hot_streams"]], float)
    FCp_c = np.array([s["FCp"] for s in case["cold_streams"]], float)
    th = np.zeros((nH, K + 1))
    th[:, 0] = [s["Tin"] for s in case["hot_streams"]]
    for k in range(K):
        th[:, k + 1] = th[:, k] - q[:, :, k].sum(axis=1) / FCp_h
    tc = np.zeros((nC, K + 1))
    tc[:, K] = [s["Tin"] for s in case["cold_streams"]]
    for k in range(K - 1, -1, -1):
        tc[:, k] = tc[:, k + 1] + q[:, :, k].sum(axis=0) / FCp_c
    return th, tc


def _yg_min_approach(q: np.ndarray, case: dict) -> float:
    """Menor acercamiento del diseno (proceso-proceso y servicios)."""
    nH, nC, K = case["nH"], case["nC"], case["K"]
    th, tc = _yg_cascade(q, case)
    util = case["utilities"]
    worst = np.inf
    for k in range(K):
        for i in range(nH):
            for j in range(nC):
                if q[i, j, k] > EPS_Q:
                    worst = min(worst, th[i, k] - tc[j, k], th[i, k + 1] - tc[j, k + 1])
    for i in range(nH):
        Tout_h = case["hot_streams"][i]["Tout"]
        if th[i, K] - Tout_h > 1e-9:      # queda duty para servicio frio
            worst = min(worst, th[i, K] - util["cold"]["Tout"],
                        Tout_h - util["cold"]["Tin"])
    for j in range(nC):
        Tout_c = case["cold_streams"][j]["Tout"]
        if Tout_c - tc[j, 0] > 1e-9:      # queda duty para servicio caliente
            worst = min(worst, util["hot"]["Tin"] - Tout_c,
                        util["hot"]["Tout"] - tc[j, 0])
    return float(worst)


def _yg_raw_loads(x: np.ndarray, case: dict) -> np.ndarray:
    """Cargas por etapa como fraccion del duty remanente (orden k, i, j)."""
    nH, nC, K = case["nH"], case["nC"], case["K"]
    FCp_h = np.array([s["FCp"] for s in case["hot_streams"]], float)
    FCp_c = np.array([s["FCp"] for s in case["cold_streams"]], float)
    rem_h = FCp_h * np.array([s["Tin"] - s["Tout"] for s in case["hot_streams"]])
    rem_c = FCp_c * np.array([s["Tout"] - s["Tin"] for s in case["cold_streams"]])
    q = np.zeros((nH, nC, K))
    idx = 0
    for k in range(K):
        for i in range(nH):
            for j in range(nC):
                cap = min(rem_h[i], rem_c[j])
                if cap > EPS_Q:
                    qk = float(x[idx]) * cap
                    q[i, j, k] = qk
                    rem_h[i] -= qk
                    rem_c[j] -= qk
                idx += 1
    return q


def _evaluate_yg(x: np.ndarray, case: dict, lam: float) -> tuple[float, Status]:
    """Codificacion consistente con Yee-Grossmann, factible por reparacion."""
    nH, nC, K = case["nH"], case["nC"], case["K"]
    U, DTmin = case["U"], case["DTmin"]
    costs = case["costs"]
    Cf, Ca, beta = costs["Cf"], costs["Ca"], costs.get("beta", 1.0)
    util = case["utilities"]

    q0 = _yg_raw_loads(x, case)

    # --- proyeccion: mayor alpha en [0,1] que cumple DTmin en todas partes
    if _yg_min_approach(q0, case) >= DTmin:
        alpha = 1.0
    elif _yg_min_approach(np.zeros_like(q0), case) < DTmin:
        return np.nan, Status.NO_CONVERGE   # ni el diseno sin integracion cumple
    else:
        lo, hi = 0.0, 1.0
        for _ in range(REPAIR_ITERS):
            mid = 0.5 * (lo + hi)
            if _yg_min_approach(q0 * mid, case) >= DTmin:
                lo = mid
            else:
                hi = mid
        alpha = lo
    q = q0 * alpha

    th, tc = _yg_cascade(q, case)
    FCp_h = np.array([s["FCp"] for s in case["hot_streams"]], float)
    FCp_c = np.array([s["FCp"] for s in case["cold_streams"]], float)
    tac = 0.0

    for k in range(K):
        for i in range(nH):
            for j in range(nC):
                qk = q[i, j, k]
                if qk <= EPS_Q:
                    continue
                dt1 = max(th[i, k] - tc[j, k], DT_FLOOR)
                dt2 = max(th[i, k + 1] - tc[j, k + 1], DT_FLOOR)
                tac += Cf + Ca * (qk / (U * _chen_lmtd(dt1, dt2))) ** beta

    for i in range(nH):
        Tout_h = case["hot_streams"][i]["Tout"]
        qcu = FCp_h[i] * (th[i, K] - Tout_h)
        if qcu > EPS_Q:
            dt1 = max(th[i, K] - util["cold"]["Tout"], DT_FLOOR)
            dt2 = max(Tout_h - util["cold"]["Tin"], DT_FLOOR)
            tac += Cf + Ca * (qcu / (U * _chen_lmtd(dt1, dt2))) ** beta + costs["Ccu"] * qcu
    for j in range(nC):
        Tout_c = case["cold_streams"][j]["Tout"]
        qhu = FCp_c[j] * (Tout_c - tc[j, 0])
        if qhu > EPS_Q:
            dt1 = max(util["hot"]["Tin"] - Tout_c, DT_FLOOR)
            dt2 = max(util["hot"]["Tout"] - tc[j, 0], DT_FLOOR)
            tac += Cf + Ca * (qhu / (U * _chen_lmtd(dt1, dt2))) ** beta + costs["Chu"] * qhu

    if not math.isfinite(tac) or tac <= 0:
        return np.nan, Status.NO_CONVERGE
    return tac, Status.OK          # factible por construccion: no hay SPEC


def load_hen_yg(short_name: str) -> LiveInstance:
    """Instancia HEN con la codificacion consistente por etapas (codificacion B)."""
    cs = _import_cases()
    case = cs.get_case(short_name)
    nH, nC, K = case["nH"], case["nC"], case["K"]
    d = nH * nC * K
    names = tuple(
        f"q[{case['hot_streams'][i]['name']},{case['cold_streams'][j]['name']},k{k+1}]"
        for k in range(K) for i in range(nH) for j in range(nC))
    return LiveInstance(
        name=f"HENYG_{short_name}", domain="HEN_YG",
        bounds=np.column_stack([np.zeros(d), np.ones(d)]),
        var_names=names, var_types=("cont",) * d,
        source=(f"2026_X1_conformal_DRO/code/case_studies.py::{short_name} (datos) + "
                f"superestructura por etapas de Yee-Grossmann con mezcla isotermica; "
                f"factible por reparacion (escalado por biseccion). Cota: "
                f"TAC >= optimo del MILP"),
        fn=lambda x, _c=case: _evaluate_yg(x, _c, 0.0))


def load_all_yg() -> list[LiveInstance]:
    cs = _import_cases()
    return [load_hen_yg(n) for n in cs.ALL_CASES]
