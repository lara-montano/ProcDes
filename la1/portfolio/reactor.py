"""Tren de CSTR exotermicos no isotermicos con multiplicidad de estados estacionarios.

POR QUE ENTRA AL PORTAFOLIO
---------------------------
Aporta dos propiedades que ninguna otra instancia en Python puro tiene:

1. **Restriccion oculta con sentido fisico.** Un CSTR exotermico puede tener
   uno o tres estados estacionarios, y un estado puede ser inestable en lazo
   abierto (el reactor oscila o se aleja de el). Un diseno en el que algun
   reactor no tiene un unico estado estacionario estable no se puede costear
   como diseno estacionario: la evaluacion no devuelve objetivo.
2. **Region factible estrecha con tres especificaciones.** La conversion final,
   el techo de temperatura y el amortiguamiento tiran en sentidos opuestos:
   operar mas caliente reduce el volumen, pero acerca el techo y el limite de
   estabilidad.

MODELO
------
Reaccion exotermica A -> B de primer orden, parametros del CSTR de Seborg
(k0 = 7.2e10 1/min, E/R = 8750 K, dH = -5e4 J/mol, rho*Cp = 239 J/(L K),
q = 100 L/min, cA_in = 1 mol/L, T_in = 350 K).

Estado estacionario del reactor i (entrada cA_ent, T_ent):

    q rho Cp (T - T_ent) + UA_i (T - Tc_i) - (-dH) V_i k(T) cA(T) = 0
    cA(T) = cA_ent / (1 + k(T) V_i / q),   k(T) = k0 exp(-E/(R T))
    UA_i = UA0 (V_i / V0)^(2/3)

Toda raiz cumple T_w < T < T_w + dT, con T_w la temperatura sin reaccion y dT
el aumento a conversion completa. Las raices se buscan en ese intervalo con una
malla de N_GRID puntos y el metodo de Brent en cada cambio de signo. Un par de
raices separado por menos de un paso de malla, como el que nace junto a un
pliegue, puede no detectarse; `run_model_verification.py` compara el conteo de
raices con un barrido independiente.

Estabilidad en lazo abierto: jacobiano del modelo dinamico

    V dcA/dt       = q (cA_ent - cA) - V k(T) cA
    V rho Cp dT/dt = q rho Cp (T_ent - T) + (-dH) V k(T) cA - UA (T - Tc)

evaluado en el estado; estable si traza < 0 y determinante > 0. Los reactores
estan en cascada, asi que el tren es estable si lo es cada reactor.

Amortiguamiento: tasa de decaimiento del modo mas lento, sigma = -max Re(lambda)
de ese jacobiano, expresada en unidades de la tasa de lavado del reactor,
epsilon = sigma V / q. Con epsilon = 0.1 una perturbacion decae con una
constante de tiempo de 10 tiempos de residencia.

Variables de diseno, d = 2n: volumen y temperatura de refrigerante de cada
reactor de la serie.

REGLA DE OPERABILIDAD
---------------------
Cada reactor debe tener un UNICO estado estacionario y debe ser estable en lazo
abierto. Con multiplicidad (ignicion y extincion posibles) o con un estado
inestable, el diseno se rechaza.

ESPECIFICACIONES (penalizadas)
------------------------------
  - Conversion final >= objetivo del caso (0.95, 0.97 y 0.99 para 2, 3 y 5
    reactores). La violacion es el exceso relativo de reactivo sin convertir,
    (cA - cA_obj) / cA_obj.
  - Temperatura de cada reactor <= T_LIMIT (370 K). La violacion es el exceso
    sobre T_LIMIT_SCALE (20 K, el margen entre el techo y la alimentacion
    nominal), sumado sobre los reactores.
  - Amortiguamiento de cada reactor epsilon >= DAMPING_MIN (0.1). La violacion
    es (DAMPING_MIN - epsilon) / DAMPING_MIN, entre 0 y 1, sumada sobre los
    reactores. Es una especificacion y no parte de la regla de operabilidad
    para que el optimo no quede sobre el salto a "sin objetivo".
Los tres umbrales (370 K, los objetivos de conversion y 0.1) son parametros
elegidos para esta suite.

MAPEO DE STATUS
---------------
NO_CONVERGE  algun reactor no tiene un unico estado estacionario estable. Sin
             objetivo.
SPEC         estados unicos y estables, pero no se alcanza la conversion, algun
             reactor supera el techo de temperatura o le falta amortiguamiento.
OK           cumple todo. La violacion se compara con cero sin tolerancia, como
             en las demas familias: un diseno sobre una especificacion activa
             puede salir OK o SPEC segun el redondeo.

LIMITACIONES QUE EL MODELO NO RESUELVE
--------------------------------------
  - La estabilidad es local. En casos raros un estado estable convive con un
    ciclo limite grande y estable, al que llevaria una perturbacion grande.
  - El techo de temperatura y la conversion son de estado estacionario. Durante
    un arranque la temperatura puede superar el techo.

"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..instance import Status
from .live import LiveInstance

K0 = 7.2e10            # 1/min
E_OVER_R = 8750.0      # K
DH = -5.0e4            # J/mol
RHO_CP = 239.0         # J/(L K)
Q_FLOW = 100.0         # L/min
CA_IN = 1.0            # mol/L
T_IN = 350.0           # K
UA0 = 5.0e4            # J/(min K) para V0
V0 = 100.0             # L
N_GRID = 2048          # puntos de la malla que acota las raices

T_LIMIT = 370.0                    # K, techo de temperatura de reactor
T_LIMIT_SCALE = T_LIMIT - T_IN     # K, escala de la violacion de temperatura
DAMPING_MIN = 0.1                  # tasa de decaimiento minima, en unidades de q/V
CONVERSION_TARGET = {"N2": 0.95, "N3": 0.97, "N5": 0.99}

CAPEX_COEF = 1000.0    # USD por L^0.6
CRF = (0.10 * 1.10 ** 10) / (1.10 ** 10 - 1)
MIN_PER_YEAR = 8400.0 * 60.0
COOLING_USD_PER_GJ = 0.35
STEAM_USD_PER_GJ = 8.0     # calor aportado por la chaqueta
PENALTY_FACTOR = 10.0

SIZES = {"N2": 2, "N3": 3, "N5": 5}
BOUNDS_V = (50.0, 500.0)       # L
BOUNDS_TC = (280.0, 340.0)     # K


def base_params(size: str) -> dict:
    """Condiciones de operacion del caso base de `size` reactores."""
    return {"q_flow": Q_FLOW, "cA_in": CA_IN, "T_in": T_IN, "ua0": UA0,
            "conv_target": CONVERSION_TARGET[size]}


def _k(T: float) -> float:
    return K0 * math.exp(-E_OVER_R / T)


def _jacket_cost(removed_J_per_min: float, added_J_per_min: float) -> float:
    """Costo anual del servicio de la chaqueta [USD/ano]."""
    return (removed_J_per_min * COOLING_USD_PER_GJ +
            added_J_per_min * STEAM_USD_PER_GJ) * MIN_PER_YEAR * 1e-9


def _trace_det(V: float, T: float, cA: float, p: dict) -> tuple[float, float]:
    """Traza y determinante del jacobiano del modelo dinamico en (T, cA)."""
    q = p["q_flow"]
    UA = p["ua0"] * (V / V0) ** (2.0 / 3.0)
    beta = (-DH) / RHO_CP
    kk = _k(T)
    dk = kk * E_OVER_R / (T * T)
    j11 = -q / V - kk
    j12 = -dk * cA
    j21 = beta * kk
    j22 = -q / V + beta * dk * cA - UA / (V * RHO_CP)
    return j11 + j22, j11 * j22 - j12 * j21


def decay_over_flush(V: float, T: float, cA: float, p: dict) -> float:
    """epsilon = -max Re(lambda) V / q: tasa de decaimiento del modo mas lento en
    unidades de la tasa de lavado. Positiva si el estado es estable."""
    tr, det = _trace_det(V, T, cA, p)
    disc = 0.25 * tr * tr - det
    max_re = 0.5 * tr + (math.sqrt(disc) if disc > 0.0 else 0.0)
    return -max_re * V / p["q_flow"]


def steady_states(V: float, Tc: float, cA_ent: float, T_ent: float,
                  p: dict) -> list[tuple[float, float, bool]]:
    """Estados estacionarios de un reactor, ordenados por temperatura.

    Devuelve una lista de (T, cA, estable). El balance de energia se escribe
    como g(T) = (q rho Cp + UA) (T - T_w) - (-dH) V k cA, con g(T_w) < 0 y
    g(T_w + dT) > 0, de modo que siempre hay al menos una raiz en el intervalo.
    """
    q = p["q_flow"]
    UA = p["ua0"] * (V / V0) ** (2.0 / 3.0)
    slope = q * RHO_CP + UA
    T_w = (q * RHO_CP * T_ent + UA * Tc) / slope
    dT = (-DH) * q * cA_ent / slope

    def g(T: float) -> float:
        kk = _k(T)
        return slope * (T - T_w) - (-DH) * V * kk * cA_ent / (1.0 + kk * V / q)

    roots: list[float] = []
    if dT <= 1e-12 * T_w:
        # alimentacion sin reactivo apreciable: el unico estado es el de no reaccion
        roots.append(T_w)
    else:
        Ts = np.linspace(T_w, T_w + dT, N_GRID)
        kv = K0 * np.exp(-E_OVER_R / Ts)
        gs = slope * (Ts - T_w) - (-DH) * V * kv * cA_ent / (1.0 + kv * V / q)
        sign = np.where(gs >= 0.0, 1, -1)
        for i in np.nonzero(sign[:-1] != sign[1:])[0]:
            T = float(brentq(g, float(Ts[i]), float(Ts[i + 1]), xtol=1e-11, rtol=1e-13))
            if roots and abs(T - roots[-1]) < 1e-9:
                continue                               # raiz sobre un nodo de la malla
            roots.append(T)
    out: list[tuple[float, float, bool]] = []
    for T in roots:
        cA = cA_ent / (1.0 + _k(T) * V / q)
        trace, det = _trace_det(V, T, cA, p)
        out.append((T, cA, bool(trace < 0.0 and det > 0.0)))
    return out


def _solve_reactor(V: float, Tc: float, cA_ent: float, T_ent: float,
                   p: dict | None = None) -> tuple[float, float]:
    """Estado de operacion de un reactor: el unico estacionario, si es estable.

    Lanza si hay multiplicidad o si el estado es inestable en lazo abierto.
    """
    states = steady_states(V, Tc, cA_ent, T_ent, p or base_params("N2"))
    if len(states) != 1 or not states[0][2]:
        raise ValueError("sin estado estacionario unico y estable")
    T, cA, _ = states[0]
    return cA, T


def _solve_reactor_cold(V: float, Tc: float, cA_ent: float, T_ent: float,
                        p: dict | None = None) -> tuple[float, float]:
    """Regla de control: el estado estable de menor temperatura (la rama fria).

    Acepta la multiplicidad. Lanza solo si ningun estado es estable. Que un
    arranque concreto llegue a este estado depende de su condicion inicial.
    """
    stable = [s for s in steady_states(V, Tc, cA_ent, T_ent, p or base_params("N2"))
              if s[2]]
    if not stable:
        raise ValueError("sin estado estacionario estable")
    T, cA, _ = stable[0]
    return cA, T


def _design(x: np.ndarray, n: int, p: dict | None = None,
            solve=_solve_reactor) -> tuple[float, float]:
    """(TAC anualizado [USD/ano], violacion normalizada de conversion, temperatura
    y amortiguamiento)."""
    p = p or base_params({2: "N2", 3: "N3", 5: "N5"}[n])
    cA, T = p["cA_in"], p["T_in"]
    capex = 0.0
    cooling_J_per_min = 0.0
    heating_J_per_min = 0.0
    over_T = 0.0
    short_damping = 0.0
    for i in range(n):
        V = float(x[2 * i])
        Tc = float(x[2 * i + 1])
        cA, T = solve(V, Tc, cA, T, p)
        capex += CAPEX_COEF * V ** 0.6
        UA = p["ua0"] * (V / V0) ** (2.0 / 3.0)
        cooling_J_per_min += max(0.0, UA * (T - Tc))
        heating_J_per_min += max(0.0, UA * (Tc - T))
        over_T += max(0.0, T - T_LIMIT) / T_LIMIT_SCALE
        short_damping += max(0.0, DAMPING_MIN - decay_over_flush(V, T, cA, p)) / DAMPING_MIN

    conversion = 1.0 - cA / p["cA_in"]
    tac = capex * CRF + _jacket_cost(cooling_J_per_min, heating_J_per_min)
    short = max(0.0, p["conv_target"] - conversion) / (1.0 - p["conv_target"])
    return tac, short + over_T + short_damping


def _bounds(n: int) -> np.ndarray:
    return np.array([list(BOUNDS_V), list(BOUNDS_TC)] * n, dtype=float)


def _penalty_weight(n: int, p: dict, solve) -> float:
    """lambda = PENALTY_FACTOR x TAC mediano de los disenos con objetivo (Sobol 256)."""
    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(_bounds(n), 256, seed=99):
        try:
            t, _ = _design(xr, n, p, solve)
        except Exception:
            continue
        if math.isfinite(t) and t > 0:
            ref.append(t)
    return PENALTY_FACTOR * float(np.median(ref)) if ref else float("nan")


def _make_fn(n: int, p: dict, lam: float, solve):
    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            tac, violation = _design(x, n, p, solve)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(tac) or tac <= 0:
            return np.nan, Status.NO_CONVERGE
        return tac + lam * violation, (Status.SPEC if violation > 0 else Status.OK)
    return fn


def _names(n: int) -> tuple[str, ...]:
    return tuple(v for i in range(n) for v in (f"V{i+1}", f"Tc{i+1}"))


def load_reactor(size: str, lam: float | None = None) -> LiveInstance:
    if size not in SIZES:
        raise ValueError(f"tamano desconocido: {size}")
    n = SIZES[size]
    p = base_params(size)
    lam_eff = float(lam) if lam is not None else _penalty_weight(n, p, _solve_reactor)
    if not math.isfinite(lam_eff):
        raise RuntimeError(f"{size}: ningun diseno tiene objetivo en el muestreo de referencia")
    return LiveInstance(
        name=f"CSTR_{size}",
        domain="REACTOR",
        bounds=_bounds(n),
        var_names=_names(n),
        var_types=("cont",) * (2 * n),
        source=(f"tren de {n} CSTR exotermicos no isotermicos (parametros de Seborg); "
                f"estado estacionario unico y estable en lazo abierto; conversion objetivo "
                f"{p['conv_target']}; T de reactor <= {T_LIMIT:g} K; amortiguamiento "
                f">= {DAMPING_MIN:g} q/V; "
                f"lambda={lam_eff:.4g} = {PENALTY_FACTOR:g}x TAC mediano"),
        fn=_make_fn(n, p, lam_eff, _solve_reactor),
    )


def load_all(lam: float | None = None) -> list[LiveInstance]:
    return [load_reactor(s, lam) for s in SIZES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
# El quinto sorteo, d, fija la razon entre el reactivo sin convertir de la
# variante y el de su caso base, (1 - 0.85 d) / (1 - 0.85), entre 0.55 y 1.57.
VARIANT_RANGES = {
    "q_flow": (0.70, 1.40),        # caudal de alimentacion
    "cA_in": (0.70, 1.40),         # concentracion de entrada
    "T_in": (-10.0, 10.0),         # temperatura de entrada (aditivo)
    "ua0": (0.60, 1.60),           # capacidad de intercambio de la chaqueta
    "conv_target": (0.90, 1.08),   # exigencia de conversion (ver arriba)
}
_EARLIER_TARGET = 0.85


def variant_params(size: str, variant: int) -> dict:
    """Condiciones de operacion de la variante `variant` del caso `size`."""
    from ..variants import perturb, seed_for

    rng = np.random.default_rng(seed_for("REACTOR", list(SIZES).index(size), variant))
    drawn = perturb({"q_flow": Q_FLOW, "cA_in": CA_IN, "T_in": T_IN, "ua0": UA0,
                     "conv_target": _EARLIER_TARGET},
                    VARIANT_RANGES, rng, additive_keys=("T_in",))
    ratio = (1.0 - drawn["conv_target"]) / (1.0 - _EARLIER_TARGET)
    drawn["conv_target"] = 1.0 - (1.0 - CONVERSION_TARGET[size]) * ratio
    if not 0.0 < drawn["conv_target"] < 1.0:
        raise ValueError(f"objetivo de conversion fuera de (0, 1): {drawn['conv_target']}")
    return drawn


def load_reactor_variant(size: str, variant: int) -> LiveInstance:
    n = SIZES[size]
    p = variant_params(size, variant)
    lam_eff = _penalty_weight(n, p, _solve_reactor)
    if not math.isfinite(lam_eff):
        lam_eff = 1.0
    return LiveInstance(
        name=f"CSTR_{size}_v{variant:02d}", domain="REACTOR", bounds=_bounds(n),
        var_names=_names(n), var_types=("cont",) * (2 * n),
        source=(f"variante {variant} de {size}: q={p['q_flow']:.1f} L/min, "
                f"cA_in={p['cA_in']:.3f}, T_in={p['T_in']:.1f} K, "
                f"UA0={p['ua0']:.3g}, X_obj={p['conv_target']:.4f}, "
                f"T<={T_LIMIT:g} K, amortiguamiento>={DAMPING_MIN:g} q/V; "
                f"lambda={lam_eff:.4g}"),
        fn=_make_fn(n, p, lam_eff, _solve_reactor))


def load_variants(n_per_case: int = 8) -> tuple[list[LiveInstance], list[str]]:
    from ..variants import filter_degenerate

    cand = [load_reactor_variant(s, v) for s in SIZES for v in range(n_per_case)]
    return filter_degenerate(cand)


# ==============================================================================
# Regla de control: aceptar la multiplicidad
# ==============================================================================
# La regla de operabilidad de arriba rechaza todo diseno con mas de un estado
# estacionario. La alternativa es aceptarlo y operar en el estado estable de
# menor temperatura (la rama fria). Es una decision de quien formula el
# problema, no de la fisica: por eso se incluye como instancia de control y se
# MIDE cuanto separa el paisaje, en lugar de elegir una y callar la otra. Las
# dos instancias del par comparten fisica, especificaciones y peso de
# penalizacion (el de la instancia principal); solo cambia la regla. Con la
# regla de control el optimo puede quedar en el limite de ignicion de un reactor.

def load_reactor_cold(size: str) -> LiveInstance:
    """Misma fisica, especificaciones y peso; regla de control para la multiplicidad."""
    n = SIZES[size]
    p = base_params(size)
    lam_eff = _penalty_weight(n, p, _solve_reactor)
    if not math.isfinite(lam_eff):
        lam_eff = 1.0
    return LiveInstance(
        name=f"CSTRCOLD_{size}", domain="REACTOR_COLD", bounds=_bounds(n),
        var_names=_names(n), var_types=("cont",) * (2 * n),
        source=(f"tren de {n} CSTR, MISMA fisica que CSTR_{size} pero con multiplicidad "
                f"se opera en el estado estable de menor temperatura; lambda={lam_eff:.4g} "
                f"(el de CSTR_{size})"),
        fn=_make_fn(n, p, lam_eff, _solve_reactor_cold))


def load_all_cold() -> list[LiveInstance]:
    return [load_reactor_cold(s) for s in SIZES]


load_all_control = load_all_cold
CONTROL_LABELS = ("estado unico y estable", "estado estable de menor temperatura")
