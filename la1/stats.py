"""Inferencia por cluster para el contraste entre suites (plan_v3 §A1 / §A5).

La unidad de inferencia es el CLUSTER, no la instancia: caso base en la suite de
proceso (145 de 164 instancias son variantes con redundancia medida) y funcion
en BBOB (las instancias-transformacion de una misma funcion
comparten estructura; Long et al. 2022, arXiv:2211.16318). Tratar instancias
como independientes es el bloqueador #1 de la auditoria del 2026-07-29: infla
p-values (p=4.3e-17 sobre datos dependientes).

Dos procedimientos, ambos sobre la diferencia de proporciones de victoria:

1. `cluster_bootstrap_diff` — IC percentil re-muestreando clusters completos
   con reemplazo, por suite. PRIMARIO si A5 lo calibra (plan_v3 §0.1.2).
2. `cluster_permutation_diff` — test de permutacion de la asignacion
   cluster→suite. FALLBACK pre-declarado si el bootstrap no calibra.

Vectorizados: B=10_000 es interactivo. `simulate_null_suite` genera datos bajo
H0 (sin efecto de suite) con estructura de cluster real, para el control
negativo A5.
"""
from __future__ import annotations

import numpy as np


def cluster_counts(win: np.ndarray, cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Agrega indicadores de victoria por cluster.

    Devuelve (wins, sizes), un elemento por cluster unico, en orden estable.
    """
    win = np.asarray(win, dtype=float)
    cluster = np.asarray(cluster)
    labels, inv = np.unique(cluster, return_inverse=True)
    wins = np.zeros(len(labels))
    sizes = np.zeros(len(labels))
    np.add.at(wins, inv, win)
    np.add.at(sizes, inv, 1.0)
    return wins, sizes


def diff_in_props(w1, n1, w2, n2) -> float:
    """p1 - p2 con proporciones agregadas sobre clusters."""
    return float(np.sum(w1) / np.sum(n1) - np.sum(w2) / np.sum(n2))


def cluster_bootstrap_diff(w1: np.ndarray, n1: np.ndarray,
                           w2: np.ndarray, n2: np.ndarray,
                           n_boot: int = 10_000, alpha: float = 0.05,
                           rng: np.random.Generator | None = None) -> dict:
    """IC percentil para p1-p2 re-muestreando clusters con reemplazo.

    Cada iteracion re-muestrea k1 clusters de la suite 1 y k2 de la suite 2 y
    recalcula la diferencia de proporciones agregadas. `significant` es True si
    el IC al (1-alpha) excluye 0.
    """
    rng = rng or np.random.default_rng()
    w1, n1, w2, n2 = map(np.asarray, (w1, n1, w2, n2))
    k1, k2 = len(w1), len(w2)
    i1 = rng.integers(0, k1, size=(n_boot, k1))
    i2 = rng.integers(0, k2, size=(n_boot, k2))
    p1 = w1[i1].sum(axis=1) / n1[i1].sum(axis=1)
    p2 = w2[i2].sum(axis=1) / n2[i2].sum(axis=1)
    boots = p1 - p2
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    obs = diff_in_props(w1, n1, w2, n2)
    return {"diff": obs, "lo": float(lo), "hi": float(hi),
            "significant": bool(lo > 0.0 or hi < 0.0), "n_boot": n_boot}


def cluster_permutation_diff(w1: np.ndarray, n1: np.ndarray,
                             w2: np.ndarray, n2: np.ndarray,
                             n_perm: int = 10_000,
                             rng: np.random.Generator | None = None) -> dict:
    """Test de permutacion bilateral: baraja que cluster pertenece a que suite.

    Bajo H0 (misma distribucion de tasas de victoria por cluster en ambas
    suites) la asignacion de clusters a suites es intercambiable. El p-value
    usa la correccion +1 estandar.
    """
    rng = rng or np.random.default_rng()
    w = np.concatenate([np.asarray(w1, float), np.asarray(w2, float)])
    n = np.concatenate([np.asarray(n1, float), np.asarray(n2, float)])
    k1, k = len(w1), len(w)
    obs = abs(diff_in_props(w1, n1, w2, n2))
    order = np.argsort(rng.random((n_perm, k)), axis=1)
    idx1 = order[:, :k1]
    tw, tn = w.sum(), n.sum()
    w1b = w[idx1].sum(axis=1)
    n1b = n[idx1].sum(axis=1)
    stat = np.abs(w1b / n1b - (tw - w1b) / (tn - n1b))
    p = (1.0 + np.sum(stat >= obs - 1e-15)) / (n_perm + 1.0)
    return {"diff": diff_in_props(w1, n1, w2, n2), "p": float(p),
            "n_perm": n_perm}


def simulate_null_suite(sizes: np.ndarray, p0: float, sigma: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Victorias por cluster bajo H0 con efecto aleatorio de cluster.

    Modelo generador: logit(p_c) = logit(p0) + z_c, z_c ~ N(0, sigma^2);
    wins_c ~ Binomial(size_c, p_c). El MISMO (p0, sigma) en ambas suites
    define la hipotesis nula de "no efecto de suite" con dependencia
    intra-cluster realista.
    """
    sizes = np.asarray(sizes)
    z = rng.normal(0.0, sigma, size=len(sizes))
    logit0 = np.log(p0 / (1.0 - p0))
    p_c = 1.0 / (1.0 + np.exp(-(logit0 + z)))
    return rng.binomial(sizes.astype(int), p_c).astype(float)


# =============================================================================
# A5 v2 (2026-07-30). El control negativo v1 DESCALIBRO los dos procedimientos
# de arriba: bootstrap percentil FPR 5.9-8.6%, permutacion cruda 3.6-11.9%
# (results/v3/a5_null_control.json). Diagnostico de la permutacion: los
# clusters de las dos suites tienen tamanos sistematicamente distintos
# (proceso ~8, BBOB 45), no son intercambiables, y permutar (w,n) mezcla
# varianzas distintas. Remedio estandar: analizar PROPORCIONES POR CLUSTER
# como unidades (cluster summaries) con estadistico studentizado, que absorbe
# la heterogeneidad de varianzas (Janssen 1997; Chung & Romano 2013).
# Los procedimientos de arriba quedan como DESCRIPTIVOS.
# =============================================================================

def _welch_parts(a: np.ndarray, b: np.ndarray):
    ka, kb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    denom = np.sqrt(va / ka + vb / kb)
    diff = a.mean() - b.mean()
    return diff, denom, va, vb, ka, kb


def welch_t_clusters(p1: np.ndarray, p2: np.ndarray) -> dict:
    """Welch t sobre proporciones de victoria POR CLUSTER (unidades = clusters).

    Estimando: diferencia de medias de proporciones por cluster (no la
    proporcion agrupada por instancia; con tamanos casi iguales dentro de cada
    suite ambas casi coinciden, y la media por cluster es el estimando correcto
    bajo dependencia intra-cluster).
    """
    from scipy import stats as sps
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    diff, denom, va, vb, ka, kb = _welch_parts(p1, p2)
    if denom == 0.0:
        return {"diff": float(diff), "t": 0.0 if diff == 0 else np.inf,
                "df": np.nan, "p": 1.0 if diff == 0 else 0.0}
    t = diff / denom
    df = (va / ka + vb / kb) ** 2 / ((va / ka) ** 2 / (ka - 1) +
                                     (vb / kb) ** 2 / (kb - 1))
    p = 2.0 * sps.t.sf(abs(t), df)
    return {"diff": float(diff), "t": float(t), "df": float(df), "p": float(p)}


def studentized_permutation(p1: np.ndarray, p2: np.ndarray,
                            n_perm: int = 10_000,
                            rng: np.random.Generator | None = None) -> dict:
    """Permutacion del estadistico t de Welch sobre proporciones por cluster.

    La studentizacion hace al test asintoticamente valido aunque los grupos
    tengan varianzas distintas (aqui: binomial con n_c distinto por suite).
    """
    rng = rng or np.random.default_rng()
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    k1 = len(p1)
    pool = np.concatenate([p1, p2])
    k = len(pool)

    def tstat(a_mat, b_mat):
        ka, kb = a_mat.shape[1], b_mat.shape[1]
        va = a_mat.var(axis=1, ddof=1)
        vb = b_mat.var(axis=1, ddof=1)
        denom = np.sqrt(va / ka + vb / kb)
        diff = a_mat.mean(axis=1) - b_mat.mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(denom > 0, diff / np.where(denom > 0, denom, 1.0),
                         np.where(diff == 0, 0.0, np.inf))
        return np.abs(t)

    obs = tstat(p1[None, :], p2[None, :])[0]
    order = np.argsort(rng.random((n_perm, k)), axis=1)
    perm = pool[order]
    stat = tstat(perm[:, :k1], perm[:, k1:])
    p = (1.0 + np.sum(stat >= obs - 1e-15)) / (n_perm + 1.0)
    return {"diff": float(p1.mean() - p2.mean()), "t_obs": float(obs),
            "p": float(p), "n_perm": n_perm}


# =============================================================================
# A5 v3 (2026-07-30). v2 calibro Welch y permutacion studentizada en 8 de 9
# celdas, pero ambas fallaron en (p0=0.05, sigma=0.5): FPR 0.074 / 0.077
# (results/v3/a5_null_control_v2.json). Diagnostico: con victorias raras y
# clusters de ~8, las proporciones por cluster son masas de ceros y la
# aproximacion t sufre la asimetria. Remedio: transformar con arcoseno-raiz,
# el estabilizador de varianza binomial clasico — var(arcsin sqrt(p_hat))
# ~ 1/(4n), INDEPENDIENTE de p — que ademas vuelve casi constante por suite
# el componente binomial de la varianza, que es justo lo que difiere entre
# suites (n_c ~ 8 vs 45).
# =============================================================================

def arcsine_props(wins: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """arcsin(sqrt(p_hat)) por cluster, con la correccion de Anscombe
    (w+3/8)/(n+3/4) que evita los bordes exactos 0 y 1."""
    wins, sizes = np.asarray(wins, float), np.asarray(sizes, float)
    p = (wins + 0.375) / (sizes + 0.75)
    return np.arcsin(np.sqrt(p))
