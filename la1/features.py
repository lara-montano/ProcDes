"""Features de paisaje (baratas) y descriptores de dominio.

Se calculan SOLO las clases que salen del mismo diseno inicial, sin evaluaciones
adicionales: ela_distr, ela_meta, ela_level, disp, ic, nbc, pca.

Nota de correccion al plan v1, que proponia saltarse ela_level por costosa: no lo
es. ela_level ajusta LDA/QDA sobre conjuntos de nivel del MISMO diseno. Las caras
de verdad, y por eso excluidas, son ela_conv, ela_curv, ela_local y cell mapping,
que si requieren evaluaciones extra.

`limo` se excluyo el 2026-07-24 tras el piloto: aunque la literatura la lista como
barata en evaluaciones, se apoya en cell mapping y exige mas de 2 celdas por
dimension, es decir >= 3^d puntos (729 para d=6; inalcanzable para la instancia
HEN de d=26). Es un hallazgo reportable: una clase que el catalogo ELA considera
barata es inutilizable en el regimen de dimension y presupuesto de este dominio.

Decision metodologica (declarada en Methods antes de mirar resultados): las
features se calculan sobre puntos VIABLES unicamente, porque es el paisaje que un
optimizador ve al descartar fallos. La viabilidad se reporta aparte como
descriptor de dominio.
"""
from __future__ import annotations

import warnings

import numpy as np

from .instance import EvalResult, Status

warnings.filterwarnings("ignore")

# Features que NO son invariantes a un reescalamiento afin de y. Medido en el
# barrido de lambda del 2026-07-24 (`piloto_resultados.md` seccion 10): al mover
# el peso de penalizacion cuatro ordenes de magnitud, estas cinco desplazan la
# instancia entre 3 y 394 unidades estandarizadas, mientras que el resto se mueve
# ~0. En objetivos con penalizacion —la practica universal en optimizacion con
# restricciones— el peso lo elige el implementador, no el problema: incluirlas
# hace que el instance space separe politicas de penalizacion.
SCALE_DEPENDENT = frozenset({
    "pca.expl_var.cov_init",
    "pca.expl_var_PC1.cov_init",
    "ela_meta.lin_simple.coef.max",
    "ic.eps_s",
    "ic.eps_ratio",
})


def is_scale_invariant(feature: str) -> bool:
    return feature not in SCALE_DEPENDENT


IDENT_RATIO = 10           # se exige n >= 10 * (numero de parametros del modelo)
LEVEL_MIN_CLASS_FRAC = 0.10  # cuantil mas chico que usa ela_level por defecto


def _meta_max_params(d: int) -> int:
    """Parametros del modelo mas complejo de ela_meta: cuadratico con interacciones."""
    return 1 + 2 * d + d * (d - 1) // 2


def _level_max_params(d: int) -> int:
    """Parametros por clase de la QDA de ela_level: covarianza llena + medias."""
    return d * (d + 1) // 2 + d


def identifiable(block: str, n: int, d: int) -> bool:
    """Regla de identificabilidad pre-declarada el 2026-07-24.

    Un feature basado en un modelo ajustado solo se calcula si la muestra
    sostiene el ajuste: n >= 10 p. Si no, se registra NA y esa instancia no
    aporta ese bloque al instance space.

    Motivo (medido, no supuesto): en la instancia HEN de d=75, ela_meta ajusta
    2925 coeficientes; con n=512 hay casi seis veces mas coeficientes que puntos,
    el adj-R2 resultante no significa nada, y con n=4096 el proceso murio por
    memoria (SIGKILL). ela_level tiene el mismo problema por la covarianza llena
    de la QDA sobre el cuantil mas chico.
    """
    if block == "meta":
        return n >= IDENT_RATIO * _meta_max_params(d)
    if block == "level":
        return LEVEL_MIN_CLASS_FRAC * n >= IDENT_RATIO * _level_max_params(d)
    return True


def _meta_model_params(model: str, d: int) -> int:
    """Coeficientes ajustados por cada metamodelo de ela_meta, incluido el intercepto."""
    return {
        "lin_simple": d + 1,
        "quad_simple": 2 * d + 1,
        "lin_w_interact": 1 + d + d * (d - 1) // 2,
        "quad_w_interact": _meta_max_params(d),
    }[model]


def ela_meta_identifiable_subset(X01: np.ndarray, y: np.ndarray) -> dict:
    """Metamodelos simples de ela_meta cuando el bloque completo no es identificable.

    NO es una reimplementacion con definiciones propias: reproduce literalmente el
    calculo de `pflacco.calculate_ela_meta` para lin_simple y quad_simple —misma
    `sklearn.linear_model.LinearRegression`, misma formula de R2 ajustado, misma
    definicion de `cond` como cociente de los coeficientes cuadraticos extremos en
    valor absoluto— y omite unicamente los dos modelos con interacciones, que son
    los que disparan el numero de parametros a d(d-1)/2.

    La equivalencia numerica con pflacco se verifica en `validate_ela_meta.py`.
    """
    from sklearn.linear_model import LinearRegression

    n, d = X01.shape
    out: dict[str, float] = {}

    if n >= IDENT_RATIO * _meta_model_params("lin_simple", d):
        m = LinearRegression().fit(X01, y)
        coef = np.abs(m.coef_)
        out["ela_meta.lin_simple.adj_r2"] = 1 - (1 - m.score(X01, y)) * (n - 1) / (n - d - 1)
        out["ela_meta.lin_simple.intercept"] = float(m.intercept_)
        out["ela_meta.lin_simple.coef.min"] = float(coef.min())
        out["ela_meta.lin_simple.coef.max"] = float(coef.max())
        out["ela_meta.lin_simple.coef.max_by_min"] = float(coef.max() / coef.min())

    if n >= IDENT_RATIO * _meta_model_params("quad_simple", d):
        Xq = np.hstack([X01, X01 ** 2])
        m = LinearRegression().fit(Xq, y)
        out["ela_meta.quad_simple.adj_r2"] = (
            1 - (1 - m.score(Xq, y)) * (n - 1) / (n - Xq.shape[1] - 1))
        quad_coef = np.abs(m.coef_[Xq.shape[1] // 2:])
        out["ela_meta.quad_simple.cond"] = float(quad_coef.max() / quad_coef.min())

    return out


def _clean(d: dict) -> dict:
    """Descarta los tiempos de calculo que pflacco mezcla con las features.

    Vienen como `<clase>.costs_runtime` y no son propiedades del paisaje: miden
    la maquina. Si se cuelan, inflan el conteo de features y aparecen como
    inestables por razones que no tienen nada que ver con el problema.
    """
    return {k: v for k, v in d.items() if "costs_runtime" not in k}


def cheap_features(X01: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """Features ELA baratas sobre X ya normalizado a [0,1]^d.

    Cada bloque se aisla: si una clase falla (muestra degenerada, clases vacias
    en los conjuntos de nivel), se registran NaN para esa clase y el resto
    sobrevive. Un fallo silencioso aqui contaminaria la tabla de estabilidad.
    """
    from pflacco.classical_ela_features import (
        calculate_dispersion,
        calculate_ela_distribution,
        calculate_ela_level,
        calculate_ela_meta,
        calculate_information_content,
        calculate_nbc,
        calculate_pca,
    )

    blocks = {
        "distr": lambda: calculate_ela_distribution(X01, y),
        "meta": lambda: calculate_ela_meta(X01, y),
        "level": lambda: calculate_ela_level(X01, y),
        "disp": lambda: calculate_dispersion(X01, y),
        "ic": lambda: calculate_information_content(X01, y, seed=seed),
        "nbc": lambda: calculate_nbc(X01, y),
        "pca": lambda: calculate_pca(X01, y),
    }

    n, d = X01.shape
    out: dict[str, float] = {}
    failed: list[str] = []
    skipped: list[str] = []
    for name, fn in blocks.items():
        if not identifiable(name, n, d):
            if name == "meta":
                # se rescatan los metamodelos simples que si sostiene la muestra
                recovered = ela_meta_identifiable_subset(X01, y)
                out.update(recovered)
                skipped.append("meta_interact" if recovered else "meta")
            else:
                skipped.append(name)
            continue
        try:
            out.update(_clean(fn()))
        except Exception:
            failed.append(name)
    out["_failed_blocks"] = ",".join(failed) if failed else ""
    out["_skipped_blocks"] = ",".join(skipped) if skipped else ""
    return out


def domain_descriptors(res: EvalResult) -> dict:
    """Descriptores especificos del dominio de simulacion de procesos.

    La tasa de restriccion oculta se adopta de la literatura DFO (Le Digabel &
    Wild 2015; Bussemaker et al. 2025); lo que el paper aporta es (a) separarla
    en cuatro desenlaces y (b) el costo por evaluacion desagregado, que documenta
    que fallar no sale barato.
    """
    out = {
        "hc_rate": res.rate(Status.NO_CONVERGE),
        "flagged_rate": res.rate(Status.FLAGGED),
        "spec_violation_rate": res.rate(Status.SPEC),
        "clean_rate": res.rate(Status.OK),
        "viable_rate": float(np.mean(res.viable)),
    }
    sec = res.seconds
    if np.isfinite(sec).any():
        for s in Status:
            m = (res.status == s) & np.isfinite(sec)
            out[f"sec_median_{s.name.lower()}"] = (
                float(np.median(sec[m])) if m.any() else np.nan
            )
        ok = (res.status == Status.OK) & np.isfinite(sec)
        bad = (res.status == Status.NO_CONVERGE) & np.isfinite(sec)
        out["cost_ratio_fail_over_ok"] = (
            float(np.median(sec[bad]) / np.median(sec[ok]))
            if ok.any() and bad.any() else np.nan
        )
    return out
