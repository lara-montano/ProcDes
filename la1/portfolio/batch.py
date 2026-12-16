"""Perfil de temperatura de un reactor por lotes (control optimo discretizado).

QUE APORTA AL PORTAFOLIO
------------------------
Estructura matematica ausente en las otras cinco familias: **un problema de
control optimo discretizado**. El vector de diseno no describe equipos sino una
trayectoria —la temperatura por intervalo—, y eso induce dos propiedades propias:

1. **Correlacion entre variables vecinas.** Intervalos contiguos actuan casi de
   la misma manera sobre el resultado, asi que el paisaje tiene direcciones casi
   neutras que crecen con la finura de la discretizacion. Es el analogo de las
   funciones mal condicionadas, pero por una razon estructural, no por diseno.
2. **Dimension gobernada por la discretizacion, no por la planta.** La misma
   fisica genera d = 5, 10 o 20 sin cambiar el problema. Ninguna otra familia
   permite separar "dimension" de "complejidad fisica".

La rama de fallo del integrador esta implementada, pero **en el rango muestreado
no se dispara**: con esta cinetica LSODA converge siempre. La familia queda por
tanto sin restriccion oculta, como STHE y HEN, y eso es dato, no omision.

MODELO
------
Reacciones consecutivas en fase liquida, primer orden, volumen constante:

    A --k1(T)--> B --k2(T)--> C,     ki = k0i exp(-Ei/(R T))

con E2 > E1: calentar acelera mas la perdida de B que su formacion, de modo que
el perfil optimo no es trivial. Tiempo de lote fijo; el control es la temperatura
constante por tramo.

Objetivo: minimizar el costo por mol de B, tomando el costo energetico como
proporcional a la integral de (T - T_ref) y penalizando el rendimiento por debajo
del objetivo.

MAPEO DE STATUS
---------------
NO_CONVERGE  el integrador falla o devuelve concentraciones no fisicas.
SPEC         integra bien pero el rendimiento de B queda bajo el objetivo.
OK           integra bien y cumple.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from ..instance import Status
from .live import LiveInstance

R_GAS = 8.314                  # J/(mol K)
K01, E1 = 2.0e7, 60000.0       # 1/min, J/mol
K02, E2 = 8.0e9, 80000.0       # E2 > E1: B se destruye mas rapido al calentar
CA0 = 1.0                      # mol/L
BATCH_TIME = 60.0              # min
T_REF = 300.0                  # K
ENERGY_USD_PER_K_MIN = 0.02
B_VALUE_USD_PER_MOL = 3.0
# El objetivo de rendimiento se DERIVA de cada instancia, no se elige.
# Especificacion = TARGET_FRACTION del mejor rendimiento alcanzable, estimado por
# el maximo sobre el mismo Sobol de referencia que fija la escala. Asi la
# exigencia significa lo mismo en el caso base y en cada variante (cinetica,
# tiempo de lote y concentracion inicial cambian lo alcanzable), y deja de ser un
# numero ajustado.
TARGET_FRACTION = 0.85
YIELD_TARGET = 0.40   # solo como respaldo si el muestreo de referencia falla
PENALTY_FACTOR = 10.0

SIZES = {"P5": 5, "P10": 10, "P20": 20}

BASE_PARAMS = {"k01": K01, "k02": K02, "cA0": CA0, "batch_time": BATCH_TIME,
               "yield_target": YIELD_TARGET}


def derive_yield_target(p: dict, n: int, n_sample: int = 256) -> float:
    """Rendimiento objetivo = TARGET_FRACTION x mejor rendimiento muestreado."""
    from ..sampling import sobol_design

    bounds = np.array([[290.0, 380.0]] * n, dtype=float)
    best = 0.0
    for xr in sobol_design(bounds, n_sample, seed=99):
        try:
            y, _ = _simulate(xr, p)
            best = max(best, y)
        except Exception:
            continue
    return TARGET_FRACTION * best if best > 0 else YIELD_TARGET


def _k(k0: float, E: float, T: float) -> float:
    return k0 * math.exp(-E / (R_GAS * T))


def _simulate(profile: np.ndarray, p: dict | None = None) -> tuple[float, float]:
    """Integra el lote. Devuelve (rendimiento de B, integral de T-T_ref)."""
    p = p or BASE_PARAMS
    n = len(profile)
    dt = p["batch_time"] / n
    y = np.array([p["cA0"], 0.0])
    energy = 0.0

    for T in profile:
        k1, k2 = _k(p["k01"], E1, float(T)), _k(p["k02"], E2, float(T))

        def rhs(_t, c):
            return [-k1 * c[0], k1 * c[0] - k2 * c[1]]

        sol = solve_ivp(rhs, (0.0, dt), y, method="LSODA",
                        rtol=1e-8, atol=1e-10, max_step=dt)
        if not sol.success:
            raise ValueError("integrador fallido")
        y = sol.y[:, -1]
        if not np.all(np.isfinite(y)) or np.any(y < -1e-6):
            raise ValueError("concentraciones no fisicas")
        y = np.clip(y, 0.0, None)
        energy += max(0.0, float(T) - T_REF) * dt

    return float(y[1]) / p["cA0"], energy


def _design(profile: np.ndarray, p: dict | None = None) -> tuple[float, float]:
    p = p or BASE_PARAMS
    yield_B, energy = _simulate(profile, p)
    if yield_B <= 1e-9:
        raise ValueError("sin producto")
    cost = energy * ENERGY_USD_PER_K_MIN + 1.0     # 1 USD de materia prima por lote
    revenue_basis = yield_B * p["cA0"] * B_VALUE_USD_PER_MOL
    objective = cost / max(revenue_basis, 1e-9)    # costo por unidad de valor producido
    violation = max(0.0, p["yield_target"] - yield_B) / p["yield_target"]
    return objective, violation


def load_batch(size: str, lam: float | None = None) -> LiveInstance:
    if size not in SIZES:
        raise ValueError(f"tamano desconocido: {size}")
    n = SIZES[size]
    bounds = np.array([[290.0, 380.0]] * n, dtype=float)
    params = dict(BASE_PARAMS)
    params["yield_target"] = derive_yield_target(params, n)

    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(bounds, 128, seed=99):
        try:
            v, _ = _design(xr, params)
            if math.isfinite(v) and v > 0:
                ref.append(v)
        except Exception:
            continue
    if not ref:
        raise RuntimeError(f"{size}: ningun perfil valido en el muestreo de referencia")
    lam_eff = float(lam) if lam is not None else PENALTY_FACTOR * float(np.median(ref))

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            obj, violation = _design(x, params)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(obj) or obj <= 0:
            return np.nan, Status.NO_CONVERGE
        return obj + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    return LiveInstance(
        name=f"BATCH_{size}",
        domain="BATCH",
        bounds=bounds,
        var_names=tuple(f"T{i+1}" for i in range(n)),
        var_types=("cont",) * n,
        source=(f"reactor por lotes A->B->C, perfil de temperatura en {n} tramos, "
                f"t_lote={BATCH_TIME:g} min, rendimiento objetivo "
                f"{params['yield_target']:.4f} (= {TARGET_FRACTION:g} x alcanzable); "
                f"lambda={lam_eff:.4g} = {PENALTY_FACTOR:g}x objetivo mediano"),
        fn=fn,
    )


def load_all(lam: float | None = None) -> list[LiveInstance]:
    return [load_batch(s, lam) for s in SIZES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
VARIANT_RANGES = {"k01": (0.5, 2.0), "k02": (0.5, 2.0), "cA0": (0.7, 1.4),
                  "batch_time": (0.6, 1.6), "yield_target": (0.85, 1.15)}


def load_batch_variant(size: str, variant: int) -> LiveInstance:
    from ..variants import perturb, seed_for

    n = SIZES[size]
    bounds = np.array([[290.0, 380.0]] * n, dtype=float)
    rng = np.random.default_rng(seed_for("BATCH", list(SIZES).index(size), variant))
    p = perturb(BASE_PARAMS, VARIANT_RANGES, rng)
    # el objetivo se re-deriva con la cinetica y el tiempo de lote de ESTA variante
    p["yield_target"] = derive_yield_target(p, n)

    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(bounds, 128, seed=99):
        try:
            v, _ = _design(xr, p)
            if math.isfinite(v) and v > 0:
                ref.append(v)
        except Exception:
            continue
    lam_eff = PENALTY_FACTOR * float(np.median(ref)) if ref else 1.0

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            obj, violation = _design(x, p)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(obj) or obj <= 0:
            return np.nan, Status.NO_CONVERGE
        return obj + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    return LiveInstance(
        name=f"BATCH_{size}_v{variant:02d}", domain="BATCH", bounds=bounds,
        var_names=tuple(f"T{i+1}" for i in range(n)), var_types=("cont",) * n,
        source=(f"variante {variant} de {size}: k01x{p['k01']/K01:.2f}, "
                f"k02x{p['k02']/K02:.2f}, cA0={p['cA0']:.3f}, "
                f"t_lote={p['batch_time']:.1f} min, rendimiento objetivo "
                f"{p['yield_target']:.3f}; lambda={lam_eff:.4g}"),
        fn=fn)


def load_variants(n_per_case: int = 8) -> tuple[list[LiveInstance], list[str]]:
    from ..variants import filter_degenerate

    return filter_degenerate([load_batch_variant(s, v)
                              for s in SIZES for v in range(n_per_case)])


# ==============================================================================
# Codificacion B: perfil lineal por tramos (retencion de primer orden)
# ==============================================================================
# La codificacion A interpreta x como la temperatura CONSTANTE de cada tramo
# (retencion de orden cero). Esta interpreta los mismos n valores como los NODOS
# de un perfil lineal por tramos (retencion de primer orden). Misma fisica, misma
# dimension, mismo vector: cambia solo como se lee.
#
# Es la dicotomia estandar al discretizar un problema de control optimo, y por eso
# es el par natural para medir cuanto separa el paisaje una decision de
# discretizacion. La codificacion A tiene saltos entre tramos; la B es continua y
# no puede representar perfiles de tipo bang-bang, que es justo lo que la teoria
# de control optimo predice para A->B->C.


def _simulate_linear(profile: np.ndarray, p: dict | None = None) -> tuple[float, float]:
    """Integra el lote con T(t) lineal por tramos entre los nodos de `profile`."""
    p = p or BASE_PARAMS
    n = len(profile)
    dt = p["batch_time"] / n
    y = np.array([p["cA0"], 0.0])
    energy = 0.0

    for i, T0 in enumerate(profile):
        T1 = float(profile[i + 1]) if i + 1 < n else float(T0)
        T0 = float(T0)

        def rhs(t, c, _T0=T0, _T1=T1):
            T = _T0 + (_T1 - _T0) * (t / dt)
            k1 = _k(p["k01"], E1, T)
            k2 = _k(p["k02"], E2, T)
            return [-k1 * c[0], k1 * c[0] - k2 * c[1]]

        sol = solve_ivp(rhs, (0.0, dt), y, method="LSODA",
                        rtol=1e-8, atol=1e-10, max_step=dt)
        if not sol.success:
            raise ValueError("integrador fallido")
        y = sol.y[:, -1]
        if not np.all(np.isfinite(y)) or np.any(y < -1e-6):
            raise ValueError("concentraciones no fisicas")
        y = np.clip(y, 0.0, None)
        energy += max(0.0, 0.5 * (T0 + T1) - T_REF) * dt

    return float(y[1]) / p["cA0"], energy


def _design_linear(profile: np.ndarray, p: dict | None = None) -> tuple[float, float]:
    p = p or BASE_PARAMS
    yield_B, energy = _simulate_linear(profile, p)
    if yield_B <= 1e-9:
        raise ValueError("sin producto")
    cost = energy * ENERGY_USD_PER_K_MIN + 1.0
    revenue = yield_B * p["cA0"] * B_VALUE_USD_PER_MOL
    objective = cost / max(revenue, 1e-9)
    violation = max(0.0, p["yield_target"] - yield_B) / p["yield_target"]
    return objective, violation


def load_batch_linear(size: str) -> LiveInstance:
    n = SIZES[size]
    bounds = np.array([[290.0, 380.0]] * n, dtype=float)
    params = dict(BASE_PARAMS)
    # el objetivo se deriva con ESTA codificacion, no se hereda de la otra
    from ..sampling import sobol_design
    best = 0.0
    for xr in sobol_design(bounds, 256, seed=99):
        try:
            yb, _ = _simulate_linear(xr, params)
            best = max(best, yb)
        except Exception:
            continue
    params["yield_target"] = TARGET_FRACTION * best if best > 0 else YIELD_TARGET

    ref = []
    for xr in sobol_design(bounds, 128, seed=99):
        try:
            v, _ = _design_linear(xr, params)
            if math.isfinite(v) and v > 0:
                ref.append(v)
        except Exception:
            continue
    lam_eff = PENALTY_FACTOR * float(np.median(ref)) if ref else 1.0

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            obj, violation = _design_linear(x, params)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(obj) or obj <= 0:
            return np.nan, Status.NO_CONVERGE
        return obj + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    return LiveInstance(
        name=f"BATCHLIN_{size}", domain="BATCH_LIN", bounds=bounds,
        var_names=tuple(f"T{i+1}" for i in range(n)), var_types=("cont",) * n,
        source=(f"reactor por lotes A->B->C, MISMA fisica que BATCH_{size} pero perfil "
                f"lineal por tramos (retencion de primer orden); rendimiento objetivo "
                f"{params['yield_target']:.4f}; lambda={lam_eff:.4g}"),
        fn=fn)


def load_all_linear() -> list[LiveInstance]:
    return [load_batch_linear(s) for s in SIZES]
