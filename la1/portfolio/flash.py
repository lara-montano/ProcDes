"""Cascada de tanques de destilacion instantanea (flash isotermico).

QUE APORTA AL PORTAFOLIO
------------------------
Aparicion y desaparicion de fases con propagacion de composicion a lo largo de
una cascada: fuera de la envolvente bifasica no hay raiz de Rachford-Rice en
(0,1) y la etapa no separa nada, de modo que el paisaje tiene regiones planas
cuya extension depende de T y P conjuntamente. Es la unica familia donde el
objetivo depende de un equilibrio entre fases.

RESTRICCION OCULTA
------------------
Esta familia no aporta restriccion oculta. Las cotas de temperatura se derivan
del rango de validez de Antoine (ver `derived_T_bounds`), de modo que el dominio
de busqueda cae dentro de ese rango y la tasa de restriccion oculta es 0. Las
restricciones ocultas de la suite vienen de COLUMN (reflujo por debajo del
minimo) y de REACTOR (estados estacionarios multiples o inestables).

MODELO
------
Mezcla ideal de tres componentes (pentano, hexano, heptano) con K_i = Psat_i(T)/P
por ley de Raoult y Antoine en forma log10(Psat[bar]) = A - B/(C + T[K]).

Por etapa se resuelve Rachford-Rice para la fraccion vaporizada beta:

    sum_i  z_i (K_i - 1) / (1 + beta (K_i - 1))  =  0,   beta en (0,1)

El liquido de cada etapa alimenta la siguiente; el vapor se colecta. Variables de
diseno, d = 2 * n_etapas: temperatura y presion de cada etapa.

Objetivo: TAC = capex de recipientes + calor neto de cada etapa + recompresion
del vapor de las etapas a vacio, con especificacion sobre la recuperacion del
ligero en el vapor total.

MAPEO DE STATUS
---------------
NO_CONVERGE  T fuera del rango de validez de Antoine de algun componente, o
             fallo numerico. El modelo no puede pronunciarse.
SPEC         el diseno existe pero no alcanza la recuperacion objetivo.
OK           existe y cumple.

TERMINOS DE COSTO
-----------------
  - Vacio: el vapor de cada etapa que opera bajo 1 atm se recomprime a 1 atm,
    con trabajo isotermico de gas ideal dividido entre una eficiencia (0.75,
    valor elegido para esta suite); la electricidad cuesta 0.10 USD/kWh, el
    precio de la familia STHE.
  - Calor de etapa con signo, q = L Cp (T - T_prev) + V lambda: si es positivo
    se cobra como calor y si es negativo como agua de enfriamiento (0.35 USD/GJ,
    el precio de COLUMN y REACTOR). Un flasheo a menor presion puede asi tomar
    su calor latente del calor sensible del liquido.
  - Los n recipientes se cobran siempre, aunque una etapa vaporice todo el
    liquido.

En los mejores disenos la ultima etapa activa queda en la presion mas baja de
la caja, que actua como limite de vacio del equipo; el articulo lo declara.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..instance import Status
from .live import LiveInstance

# Antoine: log10(P[bar]) = A - B/(C + T[K]); rango de validez en K
ANTOINE = {
    "n-pentane": (3.9892, 1070.617, -40.454, 268.0, 341.0),
    "n-hexane": (4.00266, 1171.530, -48.784, 286.0, 343.0),
    "n-heptane": (4.02832, 1268.636, -56.199, 299.0, 372.0),
}
COMPONENTS = tuple(ANTOINE)
Z_FEED = np.array([0.4, 0.35, 0.25])
F_FEED = 100.0             # kmol/h
LATENT_KJ_PER_KMOL = 28000.0
CP_KJ_PER_KMOL_K = 190.0
T_FEED = 300.0
HEAT_USD_PER_GJ = 8.0
HOURS_PER_YEAR = 8400.0
CRF = (0.10 * 1.10 ** 10) / (1.10 ** 10 - 1)
RECOVERY_TARGET = 0.70
PENALTY_FACTOR = 10.0
# Costo del vacio
ELEC_USD_PER_KWH = 0.10     # el mismo precio que la familia STHE
CW_USD_PER_GJ = 0.35        # calor retirado de una etapa; el precio de COLUMN y REACTOR
ETA_VACUUM = 0.75           # eficiencia de la recompresion; valor elegido
P_ATM_BAR = 1.01325
R_GAS_KJ_PER_KMOL_K = 8.314

SIZES = {"S2": 2, "S3": 3, "S4": 4}

BASE_PARAMS = {"z_feed": Z_FEED.copy(), "F": F_FEED, "T_feed": T_FEED,
               "recovery_target": RECOVERY_TARGET}


def _psat_raw(name: str, T: float) -> float:
    """Antoine SIN comprobar validez. Solo para derivar cotas, nunca para evaluar."""
    A, B, C, _, _ = ANTOINE[name]
    return 10.0 ** (A - B / (C + T))


def bubble_T(z, P: float) -> float:
    """Punto de burbuja de la mezcla ideal a presion P."""
    return brentq(lambda T: sum(zi * _psat_raw(c, T) for zi, c in zip(z, COMPONENTS)) - P,
                  200.0, 600.0)


def dew_T(z, P: float) -> float:
    """Punto de rocio de la mezcla ideal a presion P."""
    return brentq(lambda T: sum(zi * P / _psat_raw(c, T) for zi, c in zip(z, COMPONENTS)) - 1.0,
                  200.0, 600.0)


def derived_T_bounds(z, p_lo: float, p_hi: float) -> tuple[float, float]:
    """Cotas de temperatura DERIVADAS, no ajustadas.

    Region relevante = union de las envolventes bifasicas sobre el rango de
    presion, INTERSECTADA con el rango de validez del modelo termodinamico.

    Las dos piezas y por que ambas son necesarias:

    1. Fuera de la envolvente bifasica no hay separacion: la etapa no hace nada.
       Por eso el limite inferior es el punto de burbuja a la presion mas baja y
       el superior el punto de rocio a la mas alta.
    2. Fuera del rango tabulado de Antoine la presion de vapor no significa nada.
       Un diseno que opera ahi no es un diseno que un ingeniero propondria.

    Para esta alimentacion la envolvente llega a 384 K pero Antoine solo vale
    hasta 341 K (limite del pentano): el modelo NO cubre toda la region que la
    fisica hace interesante. Sin la interseccion, el 56 % del espacio queda sin
    objetivo y la instancia es inservible — el mismo modo de fallo que la primera
    version de HEN. Esa tension se reporta; no se esconde.

    Sustituye a las cotas [300, 345] del 2026-07-26, que se habian ELEGIDO para
    obtener una tasa de restriccion oculta "interesante". Eso era circular:
    ajustar la instancia hasta que tuviera la dificultad que se queria medir.
    """
    lo_phys = bubble_T(z, p_lo)
    hi_phys = dew_T(z, p_hi)
    lo_valid = max(ANTOINE[c][3] for c in COMPONENTS)
    hi_valid = min(ANTOINE[c][4] for c in COMPONENTS)
    return max(lo_phys, lo_valid), min(hi_phys, hi_valid)


def _psat(name: str, T: float) -> float:
    A, B, C, Tmin, Tmax = ANTOINE[name]
    if not (Tmin <= T <= Tmax):
        raise ValueError(f"{name}: T={T:.1f} K fuera del rango de Antoine")
    return 10.0 ** (A - B / (C + T))


def _flash(z: np.ndarray, T: float, P: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Devuelve (beta, x, y). beta=0 liquido saturado o subenfriado, 1 = todo vapor."""
    K = np.array([_psat(c, T) / P for c in COMPONENTS])
    if np.all(K < 1.0):
        return 0.0, z.copy(), np.zeros_like(z)
    if np.all(K > 1.0):
        return 1.0, np.zeros_like(z), z.copy()

    def rr(b: float) -> float:
        return float(np.sum(z * (K - 1.0) / (1.0 + b * (K - 1.0))))

    lo, hi = 1e-10, 1.0 - 1e-10
    if rr(lo) * rr(hi) > 0:            # sin raiz: una sola fase pese al criterio
        return (0.0, z.copy(), np.zeros_like(z)) if rr(lo) < 0 else (1.0, np.zeros_like(z), z.copy())
    beta = brentq(rr, lo, hi, xtol=1e-12)
    x = z / (1.0 + beta * (K - 1.0))
    return beta, x, K * x


def _design(xv: np.ndarray, n: int, p: dict | None = None) -> tuple[float, float]:
    p = p or BASE_PARAMS
    z = np.asarray(p["z_feed"], float).copy()
    L = p["F"]
    vapor_light = 0.0
    duty_kJ_per_h = 0.0          # calor aportado
    cool_kJ_per_h = 0.0          # calor retirado
    work_kJ_per_h = 0.0
    capex = 0.0
    T_prev = p["T_feed"]

    for i in range(n):
        T = float(xv[2 * i])
        P = float(xv[2 * i + 1])
        beta, x, y = _flash(z, T, P)
        V = L * beta
        vapor_light += V * y[0]
        # balance de energia de la etapa, con signo
        q_stage = L * CP_KJ_PER_KMOL_K * (T - T_prev) + V * LATENT_KJ_PER_KMOL
        if q_stage >= 0.0:
            duty_kJ_per_h += q_stage
        else:
            cool_kJ_per_h -= q_stage
        # recipiente vertical: volumen proporcional al flujo tratado
        capex += 9000.0 * max(L / 50.0, 0.2) ** 0.6
        if P < P_ATM_BAR and V > 0.0:
            # vacio: recompresion isotermica del vapor de la etapa hasta 1 atm
            work_kJ_per_h += (V * R_GAS_KJ_PER_KMOL_K * T *
                              math.log(P_ATM_BAR / P) / ETA_VACUUM)
        L, z, T_prev = L - V, x, T
        if L <= 1e-9:
            # las etapas restantes existen aunque no reciban liquido
            capex += (n - i - 1) * 9000.0 * 0.2 ** 0.6
            break

    tac = (capex * CRF + duty_kJ_per_h * 1e-6 * HEAT_USD_PER_GJ * HOURS_PER_YEAR
           + cool_kJ_per_h * 1e-6 * CW_USD_PER_GJ * HOURS_PER_YEAR
           + work_kJ_per_h / 3600.0 * ELEC_USD_PER_KWH * HOURS_PER_YEAR)
    recovery = vapor_light / (p["F"] * p["z_feed"][0])
    violation = max(0.0, p["recovery_target"] - recovery) / p["recovery_target"]
    return tac, violation


def load_flash(size: str, lam: float | None = None) -> LiveInstance:
    if size not in SIZES:
        raise ValueError(f"tamano desconocido: {size}")
    n = SIZES[size]
    p_lo, p_hi = 0.5, 3.0
    t_lo, t_hi = derived_T_bounds(BASE_PARAMS["z_feed"], p_lo, p_hi)
    bounds = np.array([[t_lo, t_hi], [p_lo, p_hi]] * n, dtype=float)

    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(bounds, 256, seed=99):
        try:
            t, _ = _design(xr, n)
            if math.isfinite(t) and t > 0:
                ref.append(t)
        except Exception:
            continue
    if not ref:
        raise RuntimeError(f"{size}: ningun diseno valido en el muestreo de referencia")
    lam_eff = float(lam) if lam is not None else PENALTY_FACTOR * float(np.median(ref))

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            tac, violation = _design(x, n)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(tac) or tac <= 0:
            return np.nan, Status.NO_CONVERGE
        return tac + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    names = tuple(v for i in range(n) for v in (f"T{i+1}", f"P{i+1}"))
    return LiveInstance(
        name=f"FLASH_{size}",
        domain="FLASH",
        bounds=bounds,
        var_names=names,
        var_types=("cont",) * (2 * n),
        source=(f"cascada de {n} flashes isotermicos, mezcla ideal C5/C6/C7 (Raoult + "
                f"Antoine con rango de validez); recuperacion objetivo {RECOVERY_TARGET}; "
                f"lambda={lam_eff:.4g} = {PENALTY_FACTOR:g}x TAC mediano"),
        fn=fn,
    )


def load_all(lam: float | None = None) -> list[LiveInstance]:
    return [load_flash(s, lam) for s in SIZES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
VARIANT_RANGES = {"F": (0.70, 1.40), "T_feed": (-8.0, 8.0),
                  "recovery_target": (0.80, 1.15)}


def load_flash_variant(size: str, variant: int) -> LiveInstance:
    from ..variants import perturb, seed_for

    n = SIZES[size]
    rng = np.random.default_rng(seed_for("FLASH", list(SIZES).index(size), variant))
    p = perturb(BASE_PARAMS, VARIANT_RANGES, rng, additive_keys=("T_feed",))
    # composicion: se perturba y se renormaliza
    z = np.asarray(BASE_PARAMS["z_feed"], float) * rng.uniform(0.7, 1.4, size=3)
    p["z_feed"] = z / z.sum()
    p["recovery_target"] = float(np.clip(p["recovery_target"], 0.35, 0.90))
    # las cotas se re-derivan con la composicion perturbada de ESTA variante
    p_lo, p_hi = 0.5, 3.0
    t_lo, t_hi = derived_T_bounds(p["z_feed"], p_lo, p_hi)
    bounds = np.array([[t_lo, t_hi], [p_lo, p_hi]] * n, dtype=float)

    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(bounds, 256, seed=99):
        try:
            t, _ = _design(xr, n, p)
            if math.isfinite(t) and t > 0:
                ref.append(t)
        except Exception:
            continue
    lam_eff = PENALTY_FACTOR * float(np.median(ref)) if ref else 1.0

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            tac, violation = _design(x, n, p)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(tac) or tac <= 0:
            return np.nan, Status.NO_CONVERGE
        return tac + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    names = tuple(v for i in range(n) for v in (f"T{i+1}", f"P{i+1}"))
    return LiveInstance(
        name=f"FLASH_{size}_v{variant:02d}", domain="FLASH", bounds=bounds,
        var_names=names, var_types=("cont",) * (2 * n),
        source=(f"variante {variant} de {size}: z={np.round(p['z_feed'],3).tolist()}, "
                f"F={p['F']:.1f}, T_feed={p['T_feed']:.1f} K, "
                f"recuperacion objetivo {p['recovery_target']:.3f}; lambda={lam_eff:.4g}"),
        fn=fn)


def load_variants(n_per_case: int = 8) -> tuple[list[LiveInstance], list[str]]:
    from ..variants import filter_degenerate

    return filter_degenerate([load_flash_variant(s, v)
                              for s in SIZES for v in range(n_per_case)])
