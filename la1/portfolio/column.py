"""Columna de destilacion por metodo corto (Fenske-Underwood-Gilliland).

POR QUE ENTRA AL PORTAFOLIO
---------------------------
Fisica distinta de HEN y STHE: equilibrio liquido-vapor y un acantilado en el
reflujo minimo, no transferencia de calor. Y aporta un modo de fallo que las
instancias en Python puro no tenian: **restriccion oculta genuina**. Si el
reflujo especificado cae por debajo del minimo de Underwood, la correlacion de
Gilliland no esta definida y no hay objetivo que devolver. La frontera R = Rmin
no se conoce a priori: depende de las otras variables de diseno.

MODELO
------
Mezcla binaria con volatilidad relativa constante alfa (hipotesis estandar del
metodo corto). Variables de diseno, d = 4:

    R      reflujo de operacion
    xD     fraccion del ligero en el destilado
    xB     fraccion del ligero en el fondo
    q      condicion termica de la alimentacion (1 = liquido saturado)

Correlaciones:
    Fenske      Nmin = ln[(xD/(1-xD)) ((1-xB)/xB)] / ln(alfa)
    Underwood   theta raiz de  alfa*zF/(alfa-theta) + (1-zF)/(1-theta) = 1-q
                Rmin + 1 = alfa*xD/(alfa-theta) + (1-xD)/(1-theta)
    Gilliland   X = (R-Rmin)/(R+1)
                Y = 1 - exp[ ((1+54.4X)/(11+117.2X)) ((X-1)/sqrt(X)) ]
                N = (Y + Nmin) / (1 - Y)

Costos: carcasa (Souders-Brown para el diametro) + platos + condensador +
rehervidor + servicios, anualizados con el mismo CRF y CEPCI que el resto del
corpus del autor.

MAPEO DE STATUS
---------------
NO_CONVERGE  R <= Rmin, o la raiz de Underwood no existe en (1, alfa), o N no es
             finito, o no queda vapor de agotamiento: el diseno no tiene objetivo.
             Restriccion oculta.
SPEC         el diseno existe pero no alcanza la pureza o la recuperacion
             objetivo del caso.
OK           diseno existente y dentro de especificacion.

BALANCES Y ESPECIFICACIONES
---------------------------
  - Q_reb = lambda (V - (1-q) F); Q_cond = lambda V; diametro con el mayor de
    los dos flujos de vapor; sin vapor de agotamiento no hay diseno.
  - La alimentacion llega como liquido saturado. Llevarla a q < 1 cuesta vapor
    (mismo precio que el rehervidor) y a q > 1 cuesta agua de enfriamiento; el
    acondicionador de alimentacion se costea con la misma correlacion de
    intercambiadores y esta presente en todo diseno.
  - Segunda especificacion: recuperacion del ligero en el destilado,
    D xD / (F zF) >= recovery, penalizada igual que la pureza. Valores elegidos
    para esta suite: 0.95, 0.95 y 0.98.

Generador de variantes. La pureza de cada variante se recorta a 0.997,
estrictamente dentro del rango de xD. Una variante se descarta cuando ningun
diseno de la caja puede cumplir su pureza: el reflujo minimo para xD = pureza
supera al mayor reflujo de la caja aun con la condicion de alimentacion mas
favorable (ver `attainable`). Esa regla descarta COL_HARD_v01; COL_HARD_v02 sale
por degenerada.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..instance import Status
from .live import LiveInstance

# Economia: identica a la usada en DA1/B2 para que los costos sean comparables
CEPCI_RATIO = 800.0 / 532.9
CRF = (0.10 * 1.10 ** 10) / (1.10 ** 10 - 1)
HOURS_PER_YEAR = 8400.0
STEAM_USD_PER_GJ = 8.0
CW_USD_PER_GJ = 0.35
U_REB, U_COND = 0.8, 0.5          # kW/(m2 K)
DT_REB, DT_COND = 30.0, 15.0      # acercamientos de servicio, K
TRAY_EFF = 0.7
TRAY_SPACING = 0.6                # m
LATENT_KJ_PER_KMOL = 32000.0
PENALTY_FACTOR = 10.0

CASES = {
    # nombre        alfa   zF    F [kmol/h]  pureza minima   recuperacion minima del ligero
    "EASY":      dict(alpha=2.40, zF=0.50, F=100.0, purity=0.95, recovery=0.95),
    "HARD":      dict(alpha=1.20, zF=0.50, F=100.0, purity=0.95, recovery=0.95),
    "HIGHPURITY": dict(alpha=2.40, zF=0.30, F=100.0, purity=0.995, recovery=0.98),
}

BOUNDS = np.array([
    [0.5, 12.0],    # R
    [0.80, 0.999],  # xD
    [0.001, 0.20],  # xB
    [0.5, 1.2],     # q
])
VAR_NAMES = ("R", "xD", "xB", "q")
PURITY_CLIP_MAX = 0.997        # estrictamente dentro del rango de xD


def _underwood_theta(alpha: float, zF: float, q: float) -> float:
    """Raiz de Underwood en (1, alfa). Lanza si no existe: es fallo genuino."""
    def g(t: float) -> float:
        return alpha * zF / (alpha - t) + (1.0 - zF) / (1.0 - t) - (1.0 - q)

    lo, hi = 1.0 + 1e-9, alpha - 1e-9
    a, b = g(lo), g(hi)
    if not (math.isfinite(a) and math.isfinite(b)) or a * b > 0:
        raise ValueError("sin raiz de Underwood en (1, alfa)")
    return brentq(g, lo, hi, xtol=1e-12)


def _vapor_flows(R: float, D: float, q: float, F: float) -> tuple[float, float]:
    """Vapor de rectificacion y de agotamiento [kmol/h], derrame molar constante."""
    V = (R + 1.0) * D
    return V, V - (1.0 - q) * F


def duties(x: np.ndarray, case: dict) -> tuple[float, float]:
    """(Q_reb, Q_cond) en kW del modelo activo, para el chequeo de primera ley.

    Son los mismos flujos de vapor que usa `_design`.
    """
    R, xD, xB, q = (float(v) for v in x)
    F = case["F"]
    D = F * (case["zF"] - xB) / (xD - xB)
    V, V_strip = _vapor_flows(R, D, q, F)
    return (V_strip * LATENT_KJ_PER_KMOL / 3600.0, V * LATENT_KJ_PER_KMOL / 3600.0)


def attainable(case: dict) -> bool:
    """True si algun diseno de la caja puede cumplir la pureza del caso.

    El reflujo minimo crece con xD y baja con q, asi que el menor Rmin entre los
    disenos que cumplen la pureza es el de xD = pureza y q en su cota superior.
    Si ese Rmin no cabe bajo el mayor reflujo de la caja, toda evaluacion con
    xD >= pureza cae en la restriccion oculta y la especificacion es inalcanzable.
    """
    alpha, zF, xD = case["alpha"], case["zF"], case["purity"]
    try:
        theta = _underwood_theta(alpha, zF, float(BOUNDS[3, 1]))
    except ValueError:
        return False
    Rmin = alpha * xD / (alpha - theta) + (1 - xD) / (1 - theta) - 1.0
    return bool(math.isfinite(Rmin) and Rmin < BOUNDS[0, 1])


def _design(x: np.ndarray, case: dict) -> tuple[float, float]:
    """Devuelve (TAC [USD/ano], violacion normalizada de pureza y recuperacion)."""
    R, xD, xB, q = (float(v) for v in x)
    alpha, zF, F = case["alpha"], case["zF"], case["F"]

    if not (xB < zF < xD):          # balance imposible
        raise ValueError("composiciones incoherentes")

    D = F * (zF - xB) / (xD - xB)
    B = F - D
    if D <= 0 or B <= 0:
        raise ValueError("flujos no positivos")

    Nmin = math.log((xD / (1 - xD)) * ((1 - xB) / xB)) / math.log(alpha)
    theta = _underwood_theta(alpha, zF, q)
    Rmin = alpha * xD / (alpha - theta) + (1 - xD) / (1 - theta) - 1.0
    if not math.isfinite(Rmin) or R <= Rmin:
        raise ValueError("R por debajo del reflujo minimo")

    X = (R - Rmin) / (R + 1.0)
    Y = 1.0 - math.exp(((1.0 + 54.4 * X) / (11.0 + 117.2 * X)) *
                       ((X - 1.0) / math.sqrt(X)))
    N = (Y + Nmin) / (1.0 - Y)
    if not math.isfinite(N) or N <= Nmin:
        raise ValueError("Gilliland no da un numero de etapas valido")

    N_real = N / TRAY_EFF
    # Derrame molar constante: vapor de rectificacion y de agotamiento [kmol/h]
    V, V_strip = _vapor_flows(R, D, q, F)
    if V_strip <= 0.0:
        raise ValueError("sin vapor de agotamiento")
    Q_cond = V * LATENT_KJ_PER_KMOL / 3600.0           # kW
    Q_reb = V_strip * LATENT_KJ_PER_KMOL / 3600.0      # kW
    # La alimentacion llega como liquido saturado (q = 1): vaporizar una fraccion
    # (q < 1) o subenfriar (q > 1) tiene su propio servicio e intercambiador.
    Q_feed = abs(1.0 - q) * F * LATENT_KJ_PER_KMOL / 3600.0   # kW

    # Diametro por Souders-Brown simplificado (vapor ideal a 1 bar, 350 K), con el
    # mayor de los dos flujos de vapor
    v_mol = 22.4 * (350.0 / 273.0)                     # m3/kmol
    Qv = max(V, V_strip) * v_mol / 3600.0              # m3/s
    u_max = 1.0                                        # m/s
    Dcol = max(math.sqrt(4.0 * Qv / (math.pi * u_max)), 0.3)
    H = TRAY_SPACING * N_real + 3.0

    # Carcasa y platos: forma de las correlaciones de Guthrie segun Douglas (1988),
    # con D y H en m. La carcasa es la correlacion de recipiente de Luyben (2013,
    # 2a ed., Tabla 4.1), que no declara indice de costo; el 235 de los platos no
    # tiene base documentada (cotejo de fuentes del 2026-11-17). CEPCI_RATIO
    # multiplica todo el capital, carcasa y platos incluidos.
    shell = 17640.0 * (Dcol ** 1.066) * (H ** 0.802)
    trays = N_real * 235.0 * (Dcol ** 1.55)
    A_reb = Q_reb / (U_REB * DT_REB)
    A_cond = Q_cond / (U_COND * DT_COND)
    if q < 1.0:                                        # precalentador con vapor
        A_feed = Q_feed / (U_REB * DT_REB)
        feed_price = STEAM_USD_PER_GJ
    else:                                              # subenfriador con agua
        A_feed = Q_feed / (U_COND * DT_COND)
        feed_price = CW_USD_PER_GJ
    # Intercambiadores: Towler-Sinnott 2a ed. (2013), 'Ce = 28,000 + 54 A^1.2'. El
    # acondicionador de alimentacion existe en todo diseno (sin cargo fijo que
    # aparezca o desaparezca en q = 1).
    hx = sum(28000.0 + 54.0 * (A ** 1.2) for A in (A_reb, A_cond, A_feed))
    capex = (shell + trays + hx) * CEPCI_RATIO

    opex = (Q_reb * STEAM_USD_PER_GJ + Q_cond * CW_USD_PER_GJ +
            Q_feed * feed_price) * 3600e-6 * HOURS_PER_YEAR
    tac = capex * CRF + opex

    recovery = D * xD / (F * zF)
    violation = (max(0.0, case["purity"] - xD) / case["purity"] +
                 max(0.0, case["recovery"] - recovery) / case["recovery"])
    return tac, violation


def load_column(case_name: str, lam: float | None = None) -> LiveInstance:
    if case_name not in CASES:
        raise ValueError(f"caso desconocido: {case_name}")
    case = CASES[case_name]

    # Escala de costo: mediana del TAC sobre los disenos factibles de un Sobol de
    # referencia. Un diseno fijo no sirve: en el caso HARD (alfa=1.2) el reflujo
    # minimo es alto y cualquier punto elegido a mano cae bajo Rmin.
    from ..sampling import sobol_design
    ref_vals = []
    for xr in sobol_design(BOUNDS, 256, seed=99):
        try:
            t, _ = _design(xr, case)
            if math.isfinite(t) and t > 0:
                ref_vals.append(t)
        except Exception:
            continue
    if not ref_vals:
        raise RuntimeError(f"{case_name}: ningun diseno factible en el muestreo de referencia")
    lam_eff = float(lam) if lam is not None else PENALTY_FACTOR * float(np.median(ref_vals))

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            tac, violation = _design(x, case)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(tac) or tac <= 0:
            return np.nan, Status.NO_CONVERGE
        y = tac + lam_eff * violation
        return y, (Status.SPEC if violation > 0 else Status.OK)

    return LiveInstance(
        name=f"COL_{case_name}",
        domain="COLUMN",
        bounds=BOUNDS.copy(),
        var_names=VAR_NAMES,
        var_types=("cont",) * 4,
        source=(f"metodo corto FUG, binaria alfa={case['alpha']}, zF={case['zF']}, "
                f"pureza minima {case['purity']}, recuperacion minima {case['recovery']}; "
                f"lambda={lam_eff:.4g} = {PENALTY_FACTOR:g}x TAC de referencia"),
        fn=fn,
    )


def load_all(lam: float | None = None) -> list[LiveInstance]:
    return [load_column(c, lam) for c in CASES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
VARIANT_RANGES = {
    "alpha": (0.85, 1.30),     # separacion mas facil o mas dificil
    "zF": (0.70, 1.30),        # composicion de alimentacion
    "F": (0.70, 1.40),         # caudal
    "purity": (0.98, 1.01),    # exigencia de pureza
}


def load_column_variant(case_name: str, variant: int) -> LiveInstance:
    from ..variants import perturb, seed_for

    base = CASES[case_name]
    rng = np.random.default_rng(
        seed_for("COLUMN", list(CASES).index(case_name), variant))
    case = perturb(base, VARIANT_RANGES, rng)
    case["zF"] = float(np.clip(case["zF"], 0.15, 0.75))
    case["purity"] = float(np.clip(case["purity"], 0.85,
                                   PURITY_CLIP_MAX))
    case["alpha"] = float(max(case["alpha"], 1.05))   # alpha<=1 no separa

    from ..sampling import sobol_design
    ref = []
    for xr in sobol_design(BOUNDS, 256, seed=99):
        try:
            t, _ = _design(xr, case)
            if math.isfinite(t) and t > 0:
                ref.append(t)
        except Exception:
            continue
    lam_eff = PENALTY_FACTOR * float(np.median(ref)) if ref else 1.0

    def fn(x: np.ndarray) -> tuple[float, Status]:
        try:
            tac, violation = _design(x, case)
        except Exception:
            return np.nan, Status.NO_CONVERGE
        if not math.isfinite(tac) or tac <= 0:
            return np.nan, Status.NO_CONVERGE
        return tac + lam_eff * violation, (Status.SPEC if violation > 0 else Status.OK)

    VARIANT_CASE[f"COL_{case_name}_v{variant:02d}"] = case
    return LiveInstance(
        name=f"COL_{case_name}_v{variant:02d}", domain="COLUMN",
        bounds=BOUNDS.copy(), var_names=VAR_NAMES, var_types=("cont",) * 4,
        source=(f"variante {variant} de {case_name}: alpha={case['alpha']:.3f}, "
                f"zF={case['zF']:.3f}, F={case['F']:.1f}, pureza={case['purity']:.4f}; "
                f"lambda={lam_eff:.4g}"),
        fn=fn)


VARIANT_CASE: dict[str, dict] = {}       # nombre de variante -> caso perturbado
UNATTAINABLE: list[str] = []             # variantes descartadas por pureza inalcanzable


def load_variants(n_per_case: int = 8) -> tuple[list[LiveInstance], list[str]]:
    """Variantes validas y nombres descartados (degeneradas o inalcanzables)."""
    from ..variants import filter_degenerate

    cand = [load_column_variant(c, v) for c in CASES for v in range(n_per_case)]
    keep, dropped = filter_degenerate(cand)
    UNATTAINABLE.clear()
    ok = []
    for inst in keep:
        if attainable(VARIANT_CASE[inst.name]):
            ok.append(inst)
        else:
            UNATTAINABLE.append(inst.name)
    out_dropped = sorted(dropped + UNATTAINABLE)
    return ok, out_dropped
