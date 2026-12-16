"""Intercambiadores de calor de casco y tubos (Bell-Delaware) — 4 instancias.

Usa el modelo de `la1/vendor/` (tomado del proyecto STHE-Wasserstein y adaptado
para la suite): `sthe_model` califica una geometria fija en un punto de operacion, y `penalized_loss` es la funcion que
las metaheuristicas del comparativo minimizan. Esa es exactamente la caja negra
que LA1 necesita: R^12 -> R.

d = 12, con cinco variables discretas codificadas como continuas (indice de tubo
y cuatro selectores que `decode_discrete` convierte en categorias). El paisaje
resultante tiene mesetas por construccion, y eso es una propiedad del dominio que
conviene reportar, no un defecto del muestreo.

Modelo: la1/vendor/sthe_model.py (ver la1/vendor/README.md). El lado coraza sigue
el metodo de Bell-Delaware con los factores de correccion y las caidas de presion
de Taborek segun Serth y Lestina (2014), ec. 6.7 a 6.16 y 6.52 a 6.57, incluidas
sus formas laminares, con a1 = 1.498 en el arreglo de 45 grados con
10 < Re_s <= 100 y b2 = +0.022 en el de 90 grados con 10^3 < Re_s <= 10^4. No
fijar las opciones smooth_regimes ni props_of_T en los casos: la suite usa el
modelo base.

Variantes inalcanzables. La perturbacion de las
temperaturas puede pedir un calor que ningun intercambiador entrega: en CASE3
las entradas caliente y fria distan solo 10 K, y en tres variantes la salida
caliente exigida queda por debajo de la entrada fria (efectividad termica
requerida mayor que uno). El filtro de degeneracion no las detectaba porque su
objetivo penalizado no es constante. `attainable` las descarta por segunda ley:
salen STHE_CASE3_v02, v06 y v07, ademas de v03 y v05, que salen por
degeneradas.

Mapeo de status:
  OK           feasible_full: cumple duty, caidas de presion y limites geometricos.
  SPEC         viola duty o caida de presion (g_Q, g_t, g_s): restriccion conocida
               y cuantificable, no oculta.
  FLAGGED      cumple el nucleo termico pero viola ventana de velocidad o
               esbeltez L/D: el analogo de "converge con advertencia".
  NO_CONVERGE  el modelo lanza excepcion o devuelve TAC no finito.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..instance import Status
from .live import LiveInstance


CASES = ("CASE1", "CASE2", "CASE3", "CASE4")
# La penalizacion se escala por caso, igual que en HEN: lambda = PENALTY_FACTOR
# * mediana del objetivo SIN penalizar sobre un Sobol de referencia. El valor
# absoluto 1e4 del comparativo de origen no es comparable entre instancias de
# escalas distintas, y el barrido de lambda del 2026-07-24 mostro que la eleccion
# del peso mueve el paisaje mas que el propio problema.
PENALTY_FACTOR = 10.0
SCALE_SAMPLE = 256
_SCALE_CACHE: dict[str, float] = {}
UNATTAINABLE: list[str] = []          # variantes descartadas por segunda ley


def _import_sthe():
    """Modelo Bell-Delaware de `la1/vendor/`."""
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import config_case_studies as cfg  # type: ignore
    import sthe_model as sm  # type: ignore
    import wdro_core as wc  # type: ignore

    return cfg, sm, wc


def _scale(case_name: str) -> float:
    """Escala de costo del caso: mediana del objetivo sin penalizar."""
    if case_name not in _SCALE_CACHE:
        from ..sampling import sobol_design
        inst = load_sthe(case_name, lam=0.0)
        y = inst.evaluate(sobol_design(inst.bounds, SCALE_SAMPLE, seed=99)).y
        _SCALE_CACHE[case_name] = float(np.nanmedian(y))
    return _SCALE_CACHE[case_name]


def load_sthe(case_name: str, lam: float | None = None) -> LiveInstance:
    if case_name not in CASES:
        raise ValueError(f"caso desconocido: {case_name}")
    cfg, sm, wc = _import_sthe()
    case = getattr(cfg, case_name)
    xi_0, _, _ = cfg.get_xi_bounds(case)

    db = cfg.DESIGN_BOUNDS
    bounds = np.column_stack([np.asarray(db["lb"], float), np.asarray(db["ub"], float)])
    var_names = tuple(n.split(" (")[0] for n in db["names"])
    # selTub y los cuatro selectores son discretos aunque se muestreen continuos
    discrete = {1, 2, 3, 4, 5}
    var_types = tuple("int" if i in discrete else "cont" for i in range(bounds.shape[0]))

    lam_eff = float(lam) if lam is not None else PENALTY_FACTOR * _scale(case_name)

    def fn(x: np.ndarray) -> tuple[float, Status]:
        y = float(wc.penalized_loss(x, xi_0, case, lam_eff))
        if not np.isfinite(y):
            return np.nan, Status.NO_CONVERGE
        try:
            res = sm.sthe_model(x, xi_0, case)
        except Exception:
            return y, Status.FLAGGED
        if not res.get("feasible_core", False):
            return y, Status.SPEC
        if not res.get("feasible_full", res.get("feasible", True)):
            return y, Status.FLAGGED
        return y, Status.OK

    return LiveInstance(
        name=f"STHE_{case_name}",
        domain="STHE",
        bounds=bounds,
        var_names=var_names,
        var_types=var_types,
        source=f"la1/vendor/{{sthe_model,wdro_core,config_case_studies}}.py "
               f"— {case_name}; objetivo = penalized_loss en xi nominal, lambda={lam_eff:g}",
        fn=fn,
    )


def load_all(lam: float | None = None) -> list[LiveInstance]:
    return [load_sthe(c, lam) for c in CASES]


# ==============================================================================
# Variantes parametricas
# ==============================================================================
# Prueba de si el portafolio puede crecer sin escribir mas evaluadores: se
# perturban las CONDICIONES DE OPERACION del caso (temperaturas, caudales,
# ensuciamiento, limites de caida de presion), no las variables de diseno. Cada
# perturbacion es un problema distinto para el disenador: cambia el duty
# requerido, el pinch disponible y la holgura hidraulica.
#
# La pregunta que responde el experimento es si esas variantes se DISPERSAN en el
# espacio de features o se apelmazan. Si se apelmazan, no son instancias: son una
# instancia con ruido, y el portafolio no crece por esta via.

VARIANT_RANGES = {
    "T_h_in_0": (-12.0, 12.0),     # K, aditivo
    "T_c_in_0": (-8.0, 8.0),       # K, aditivo
    "T_h_out_0": (-8.0, 8.0),      # K, aditivo (mueve el duty exigido)
    "m_h_0": (0.70, 1.40),         # multiplicativo
    "m_c_0": (0.70, 1.40),         # multiplicativo
    "R_f_t_0": (0.50, 2.00),       # multiplicativo
    "R_f_s_0": (0.50, 2.00),       # multiplicativo
    "dP_t_max": (0.60, 1.60),      # multiplicativo
    "dP_s_max": (0.60, 1.60),      # multiplicativo
}


def _perturb_case(base: dict, rng: np.random.Generator) -> dict:
    case = dict(base)
    for key, (lo, hi) in VARIANT_RANGES.items():
        if key.startswith("T_"):
            case[key] = base[key] + float(rng.uniform(lo, hi))
        else:
            case[key] = base[key] * float(rng.uniform(lo, hi))
    # coherencia fisica: el objetivo caliente debe quedar por encima del frio de
    # entrada con margen, y por debajo de su propia entrada
    case["T_h_out_0"] = min(max(case["T_h_out_0"], case["T_c_in_0"] + 5.0),
                            case["T_h_in_0"] - 5.0)
    # derivadas que config_case_studies calcula a mano tras definir el dict
    case["Pr_s"] = case["Cp_s"] * case["Vis_s"] / case["k_s"]
    case["Pr_t"] = case["Cp_t"] * case["Vis_t"] / case["k_t"]
    case["Q_req"] = case["m_h_0"] * case["Cp_s"] * (case["T_h_in_0"] - case["T_h_out_0"])
    case["T_h_out_target"] = case["T_h_out_0"]
    case["name"] = base.get("name", "") + " (variante)"
    return case


def attainable(case: dict) -> bool:
    """True si el calor exigido es compatible con la segunda ley.

    El calor maximo que puede intercambiarse es C_min (T_h,in - T_c,in), con C_min
    la menor de las dos capacidades calorificas de flujo. Si el calor exigido lo
    iguala o lo supera, la efectividad requerida es uno o mas y ningun diseno
    puede cumplir la especificacion, sea cual sea su geometria.
    """
    dT = case["T_h_in_0"] - case["T_c_in_0"]
    if dT <= 0.0:
        return False
    c_min = min(case["m_h_0"] * case["Cp_s"], case["m_c_0"] * case["Cp_t"])
    return bool(case["Q_req"] < c_min * dT)


def variant_case(case_name: str, variant: int) -> dict:
    """Caso perturbado de la variante (misma semilla que `load_sthe_variant`)."""
    cfg, _, _ = _import_sthe()
    rng = np.random.default_rng(1000 * (CASES.index(case_name) + 1) + variant)
    return _perturb_case(getattr(cfg, case_name), rng)


def _is_degenerate(inst: LiveInstance, n: int = 256) -> bool:
    """Rechaza variantes cuyo objetivo es (casi) constante sobre la muestra.

    Una perturbacion puede dejar el caso fisicamente imposible: entonces todo
    diseno falla con la misma penalizacion, y = constante, y las features ELA
    colapsan a valores degenerados (ic.m0 = 0, disp.ratio = 1) que ademas
    coinciden entre variantes distintas porque solo dependen de X. En el primer
    barrido del 2026-07-25 eso inflo la dispersion medida: cinco variantes de
    CASE3 daban distancias identicas de 8.949 al caso base.
    """
    from ..sampling import sobol_design
    y = inst.evaluate(sobol_design(inst.bounds, n, seed=5)).y
    y = y[np.isfinite(y)]
    if len(y) < 20:
        return True
    return float(np.std(y) / max(abs(np.mean(y)), 1e-12)) < 1e-6


def load_sthe_variant(case_name: str, variant: int) -> LiveInstance:
    """Variante v-esima del caso base, con semilla derivada de (caso, variante)."""
    cfg, sm, wc = _import_sthe()
    base = getattr(cfg, case_name)
    # Semilla determinista: hash() sobre str esta aleatorizado por proceso
    # (PYTHONHASHSEED), asi que usarlo haria que la misma variante fuera un caso
    # distinto en cada corrida.
    rng = np.random.default_rng(1000 * (CASES.index(case_name) + 1) + variant)
    case = _perturb_case(base, rng)
    xi_0, _, _ = cfg.get_xi_bounds(case)

    db = cfg.DESIGN_BOUNDS
    bounds = np.column_stack([np.asarray(db["lb"], float), np.asarray(db["ub"], float)])
    var_names = tuple(n.split(" (")[0] for n in db["names"])
    discrete = {1, 2, 3, 4, 5}
    var_types = tuple("int" if i in discrete else "cont" for i in range(bounds.shape[0]))

    from ..sampling import sobol_design
    probe = sobol_design(bounds, SCALE_SAMPLE, seed=99)
    raw = np.array([wc.penalized_loss(x, xi_0, case, 0.0) for x in probe], dtype=float)
    scale = float(np.nanmedian(raw[np.isfinite(raw)]))
    lam_eff = PENALTY_FACTOR * scale

    def fn(x: np.ndarray) -> tuple[float, Status]:
        y = float(wc.penalized_loss(x, xi_0, case, lam_eff))
        if not np.isfinite(y):
            return np.nan, Status.NO_CONVERGE
        try:
            res = sm.sthe_model(x, xi_0, case)
        except Exception:
            return y, Status.FLAGGED
        if not res.get("feasible_core", False):
            return y, Status.SPEC
        if not res.get("feasible_full", res.get("feasible", True)):
            return y, Status.FLAGGED
        return y, Status.OK

    return LiveInstance(
        name=f"STHE_{case_name}_v{variant:02d}",
        domain="STHE",
        bounds=bounds,
        var_names=var_names,
        var_types=var_types,
        source=(f"variante parametrica {variant} de {case_name}: condiciones de "
                f"operacion perturbadas (T, caudales, ensuciamiento, limites de dP); "
                f"lambda={lam_eff:.4g}"),
        fn=fn,
    )


def load_variants(n_per_case: int = 5, drop_degenerate: bool = True
                  ) -> tuple[list[LiveInstance], list[str]]:
    """Variantes validas y lista de las descartadas por degeneradas."""
    keep, dropped = [], []
    UNATTAINABLE.clear()
    for c in CASES:
        for v in range(n_per_case):
            inst = load_sthe_variant(c, v)
            if drop_degenerate and _is_degenerate(inst):
                dropped.append(inst.name)
            elif not attainable(variant_case(c, v)):
                dropped.append(inst.name)
                UNATTAINABLE.append(inst.name)
            else:
                keep.append(inst)
    return keep, dropped
