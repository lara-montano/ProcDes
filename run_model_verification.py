"""Verificacion de las implementaciones fisicas — un check falsable por familia.

Cada familia se contrasta contra un ancla EXTERNA al codigo: una solucion
analitica, una cota de otro solver, una identidad termodinamica o un
comportamiento de libro de texto. Nada de esto es circular: los criterios se
declaran aqui y el script falla ruidosamente si alguno no pasa.

CRITERIOS (PASS si y solo si):
  BATCH    max |rendimiento_numerico - rendimiento_analitico| < 1e-6 sobre una
           malla de temperaturas constantes (solucion cerrada de A->B->C de
           primer orden consecutivo).
  COLUMN   el barrido de TAC en R (caso EASY, xD=0.95, xB=0.05, q=1) tiene
           minimo INTERIOR con R*/Rmin en [1.0, 1.5] (heuristica clasica de
           reflujo optimo) y el TAC sube en ambos extremos del barrido.
  COLUMN-E primera ley alrededor de la columna con derrame molar constante y
           productos como liquido saturado: Q_cond - Q_reb = (1 - q) F lambda.
           PASS si el error relativo a Q_cond es < 1e-9 en todos los disenos
           con objetivo de 1024 puntos Sobol x 3 casos, con al menos 1000
           disenos y al menos 500 de ellos con |q - 1| > 0.01.
  REACTOR  (a) El punto nominal de
           Seborg (V = 100 L, Tc = 300 K, alimentacion a 350 K y 1 mol/L) es
           un estado estacionario del modelo: el evaluador devuelve un estado
           a menos de 0.02 K de 350 K con cA a menos de 0.001 de 0.5 mol/L.
           (b) El numero de estados estacionarios coincide con un barrido
           independiente de 20 001 temperaturas entre 250 y 700 K en 200
           reactores al azar (V, Tc, cA de entrada y T de entrada uniformes
           en [50, 500] L, [280, 340] K, [0.02, 1.4] mol/L y [300, 420] K;
           semilla 20261114). (c) La clasificacion de estabilidad coincide
           con la simulacion dinamica (LSODA) en todos los estados no
           marginales de esos reactores: un estado clasificado estable y
           perturbado +0.5 K vuelve a menos de 0.05 K en 400 min, y uno
           clasificado inestable se aleja mas de 1 K. Se excluyen los estados
           cuya mayor parte real de los valores propios es menor que 0.02
           1/min en valor absoluto, porque 400 min no bastan para decidirlos.
           (d) Las comparaciones (b) y (c) se repiten sobre el reactor nominal,
           porque los reactores al azar casi nunca tienen tres estados
           (V = 100 L, alimentacion a 350 K y
           1 mol/L) con Tc de 280 a 340 K en pasos de 0.25 K (241 reactores),
           donde si hay tres estados. Mismo criterio que (b) y (c), y ademas
           al menos 20 de esos reactores deben tener tres estados.
           (e) La tasa de decaimiento que usa el evaluador
           (`decay_over_flush`, de la traza y el determinante) coincide con la
           de un jacobiano obtenido por diferencias finitas centrales del
           modelo dinamico, -max Re(lambda) V / q, con error menor que 1e-4
           (relativo a max(|epsilon|, 0.01)) en todos los estados no
           marginales de (b) y (d).
           (f) Descriptivo, sin criterio: intervalos de Tc del reactor nominal con tres estados y con un solo
           estado inestable, en pasos de 0.01 K entre 280 y 340 K.
  FLASH    (a) cierre de Rachford-Rice: max(|sum x - 1|, |sum y - 1|) < 1e-9
           sobre >=300 puntos bifasicos entre 6000 muestreados; (b) beta monotona no
           decreciente en T a P fija; (c) justo encima del punto de burbuja,
           0 < beta < 0.1.
  STHE     cero violaciones de segunda ley en el rating epsilon-NTU sobre 1024
           disenos Sobol x 4 casos: Q >= 0, sin cruce de temperaturas
           (T_h_out >= T_c_in, T_c_out <= T_h_in) y salidas entre las entradas.
  HEN      cota inferior MILP respetada por el minimo muestreado en 3/3 casos
           (artefacto congelado results/milp_crosscheck.json; no se recomputa).

Salidas: results/v3/model_verification.json + figures/fig_verification_v3.{pdf,png}
Uso:     ~/.venvs/la1/bin/python run_model_verification.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "v3" / "model_verification.json"


# ==============================================================================
# BATCH: integrador vs solucion analitica
# ==============================================================================
def check_batch() -> dict:
    from la1.portfolio.batch import BASE_PARAMS, BATCH_TIME, E1, E2, K01, K02, _k, _simulate

    errs = []
    for T in np.arange(290.0, 380.1, 5.0):
        k1, k2 = _k(K01, E1, T), _k(K02, E2, T)
        cB_exact = BASE_PARAMS["cA0"] * k1 / (k2 - k1) * (
            math.exp(-k1 * BATCH_TIME) - math.exp(-k2 * BATCH_TIME))
        y_num, _ = _simulate(np.full(5, T))
        errs.append(abs(y_num - cB_exact / BASE_PARAMS["cA0"]))
    max_err = float(max(errs))
    return {"family": "BATCH",
            "check": "integrador LSODA vs solucion cerrada de A->B->C a T constante",
            "n_temperaturas": len(errs), "max_abs_error_yield": max_err,
            "criterio": "max error < 1e-6", "pass": bool(max_err < 1e-6)}


# ==============================================================================
# COLUMN: curva U de TAC con minimo interior cerca de Rmin
# ==============================================================================
def check_column() -> dict:
    from la1.portfolio.column import CASES, _design, _underwood_theta

    case = CASES["EASY"]
    xD, xB, q = 0.95, 0.05, 1.0
    theta = _underwood_theta(case["alpha"], case["zF"], q)
    rmin = case["alpha"] * xD / (case["alpha"] - theta) + (1 - xD) / (1 - theta) - 1.0

    rs = rmin + np.logspace(-2, np.log10(12.0 - rmin), 300)
    tac = np.array([_design(np.array([r, xD, xB, q]), case)[0] for r in rs])
    i_min = int(np.argmin(tac))
    r_star = float(rs[i_min])
    interior = 0 < i_min < len(rs) - 1
    ratio = r_star / rmin
    ok = bool(interior and 1.0 < ratio < 1.5
              and tac[0] > tac[i_min] and tac[-1] > tac[i_min])
    return {"family": "COLUMN",
            "check": "TAC(R) en forma de U con minimo interior (caso EASY, xD=0.95, xB=0.05, q=1)",
            "Rmin_underwood": float(rmin), "R_opt": r_star, "R_opt_sobre_Rmin": float(ratio),
            "TAC_min_usd_ano": float(tac[i_min]),
            "criterio": "minimo interior con R*/Rmin en [1.0, 1.5]", "pass": ok,
            "_curva": {"R_sobre_Rmin": (rs / rmin).tolist(), "TAC": tac.tolist()}}


# ==============================================================================
# COLUMN: primera ley alrededor de la columna
# ==============================================================================
def check_column_energy() -> dict:
    from la1.portfolio.column import BOUNDS, CASES, LATENT_KJ_PER_KMOL, _design, duties
    from la1.sampling import sobol_design

    worst, n_eval, n_q_off = 0.0, 0, 0
    for case in CASES.values():
        for x in sobol_design(BOUNDS, 1024, seed=99):
            try:
                _design(x, case)
            except Exception:
                continue                      # restriccion oculta: no hay diseno
            q_reb, q_cond = duties(x, case)
            expected = (1.0 - x[3]) * case["F"] * LATENT_KJ_PER_KMOL / 3600.0
            worst = max(worst, abs((q_cond - q_reb) - expected) / q_cond)
            n_eval += 1
            n_q_off += int(abs(x[3] - 1.0) > 0.01)
    ok = bool(n_eval >= 1000 and n_q_off >= 500 and worst < 1e-9)
    return {"family": "COLUMN-E",
            "check": "primera ley: Q_cond - Q_reb = (1 - q) F lambda (3 casos, 1024 puntos Sobol c/u)",
            "n_disenos_evaluados": n_eval, "n_con_q_distinto_de_1": n_q_off,
            "max_error_relativo": float(worst),
            "criterio": "error relativo < 1e-9 en >=1000 disenos, >=500 con |q-1| > 0.01",
            "pass": ok}


# ==============================================================================
# REACTOR: punto nominal de Seborg, conteo de estados y estabilidad
# ==============================================================================
def check_reactor() -> dict:
    from scipy.integrate import solve_ivp

    from la1.portfolio import reactor as R

    p = R.base_params("N2")
    q, ua0 = p["q_flow"], p["ua0"]
    beta = (-R.DH) / R.RHO_CP

    # (a) punto nominal del libro
    nominal = R.steady_states(100.0, 300.0, R.CA_IN, R.T_IN, p)
    near = min(nominal, key=lambda st: abs(st[0] - 350.0))
    ok_a = bool(abs(near[0] - 350.0) < 0.02 and abs(near[1] - 0.5) < 0.001)

    grid = np.linspace(250.0, 700.0, 20001)

    def compare(reactors) -> dict:
        """Comparaciones (b) y (c) sobre una lista de (V, Tc, cA_ent, T_ent)."""
        acc = {"n": 0, "n_estados": 0, "n_con_tres_estados": 0, "conteo_igual": 0,
               "estables": 0, "estables_ok": 0, "inestables": 0, "inestables_ok": 0,
               "marginales": 0, "discrepancias": [],
               "decaimiento_n": 0, "decaimiento_max_err": 0.0}
        for V, Tc, cA_ent, T_ent in reactors:
            UA = ua0 * (V / R.V0) ** (2.0 / 3.0)
            states = R.steady_states(V, Tc, cA_ent, T_ent, p)
            acc["n"] += 1
            acc["n_estados"] += len(states)
            acc["n_con_tres_estados"] += len(states) == 3

            # (b) barrido independiente del balance de energia
            kv = R.K0 * np.exp(-R.E_OVER_R / grid)
            res = (q * R.RHO_CP * (grid - T_ent) + UA * (grid - Tc)
                   - (-R.DH) * V * kv * cA_ent / (1.0 + kv * V / q))
            n_scan = int(np.sum(np.sign(res[:-1]) * np.sign(res[1:]) < 0))
            acc["conteo_igual"] += n_scan == len(states)

            # (c) simulacion dinamica desde cada estado perturbado
            def rhs(t, y, V=V, Tc=Tc, cA_ent=cA_ent, T_ent=T_ent, UA=UA):
                cA, T = y
                k = R.K0 * np.exp(-R.E_OVER_R / T)
                return [q / V * (cA_ent - cA) - k * cA,
                        q / V * (T_ent - T) + beta * k * cA - UA / (V * R.RHO_CP) * (T - Tc)]

            for T, cA, stable in states:
                k = R._k(T)
                dk = k * R.E_OVER_R / (T * T)
                J = np.array([[-q / V - k, -dk * cA],
                              [beta * k, -q / V + beta * dk * cA - UA / (V * R.RHO_CP)]])
                if abs(np.linalg.eigvals(J).real.max()) < 0.02:
                    acc["marginales"] += 1
                    continue
                # (e) tasa de decaimiento del evaluador frente a diferencias finitas
                hc, hT = 1e-7 * max(abs(cA), 1e-3), 1e-6 * T
                Jfd = np.empty((2, 2))
                for j, (dc, dt) in enumerate(((hc, 0.0), (0.0, hT))):
                    fp = np.array(rhs(0.0, [cA + dc, T + dt]))
                    fm = np.array(rhs(0.0, [cA - dc, T - dt]))
                    Jfd[:, j] = (fp - fm) / (2.0 * (dc + dt))
                eps_fd = -np.linalg.eigvals(Jfd).real.max() * V / q
                eps_ev = R.decay_over_flush(V, T, cA, p)
                err = abs(eps_ev - eps_fd) / max(abs(eps_fd), 0.01)
                acc["decaimiento_max_err"] = max(acc["decaimiento_max_err"], float(err))
                acc["decaimiento_n"] += 1
                sol = solve_ivp(rhs, (0.0, 400.0), [cA, T + 0.5], method="LSODA",
                                rtol=1e-9, atol=1e-11, t_eval=np.linspace(0.0, 400.0, 2001))
                dev = np.abs(sol.y[1] - T)
                good = bool(dev[-1] < 0.05) if stable else bool(dev.max() > 1.0)
                key = "estables" if stable else "inestables"
                acc[key] += 1
                acc[key + "_ok"] += good
                if not good:
                    acc["discrepancias"].append({"V": V, "Tc": Tc, "cA_ent": cA_ent,
                                                 "T_ent": T_ent, "T": T,
                                                 "clasificado_estable": stable})
        acc["pass"] = bool(acc["conteo_igual"] == acc["n"]
                           and acc["estables_ok"] == acc["estables"]
                           and acc["inestables_ok"] == acc["inestables"]
                           and acc["estables"] + acc["inestables"] > 0)
        return acc

    # (b) y (c) sobre 200 reactores al azar
    rng = np.random.default_rng(20261114)
    N = 200
    rand = compare([(float(rng.uniform(50.0, 500.0)), float(rng.uniform(280.0, 340.0)),
                     float(rng.uniform(0.02, 1.4)), float(rng.uniform(300.0, 420.0)))
                    for _ in range(N)])
    # (d) las mismas comparaciones sobre el barrido del reactor nominal
    sweep = compare([(100.0, float(tc), R.CA_IN, R.T_IN)
                     for tc in np.arange(280.0, 340.01, 0.25)])
    ok_b = rand["conteo_igual"] == N
    ok_c = (rand["estables_ok"] == rand["estables"]
            and rand["inestables_ok"] == rand["inestables"]
            and rand["estables"] + rand["inestables"] > 0)
    ok_d = bool(sweep["pass"] and sweep["n_con_tres_estados"] >= 20)
    n_e = rand["decaimiento_n"] + sweep["decaimiento_n"]
    err_e = max(rand["decaimiento_max_err"], sweep["decaimiento_max_err"])
    ok_e = bool(n_e > 0 and err_e < 1e-4)

    # curva para la figura: todos los estados del reactor nominal al variar Tc
    tcs = np.arange(280.0, 340.01, 0.25)
    curve = {"Tc": [], "T": [], "estable": [], "Tc_operable": []}
    for tc in tcs:
        st = R.steady_states(100.0, float(tc), R.CA_IN, R.T_IN, p)
        for T, _, stable in st:
            curve["Tc"].append(float(tc)); curve["T"].append(T); curve["estable"].append(stable)
        if len(st) == 1 and st[0][2]:
            curve["Tc_operable"].append(float(tc))

    # (f) descriptivo: intervalos de Tc rechazados en el reactor nominal
    def _intervals(xs: list) -> list:
        out, start, prev = [], None, None
        for x in xs:
            if start is None:
                start = prev = x
            elif x - prev > 0.0105:
                out.append([round(start, 2), round(prev, 2)])
                start = x
            prev = x
        if start is not None:
            out.append([round(start, 2), round(prev, 2)])
        return out

    three, single_unstable = [], []
    for tc in np.round(np.arange(280.0, 340.0001, 0.01), 2):
        st = R.steady_states(100.0, float(tc), R.CA_IN, R.T_IN, p)
        if len(st) == 3:
            three.append(float(tc))
        elif len(st) == 1 and not st[0][2]:
            single_unstable.append(float(tc))
    windows = {"tres_estados": _intervals(three),
               "un_estado_inestable": _intervals(single_unstable),
               "resolucion_K": 0.01,
               "nota": "descriptivo, sin criterio; Tc del reactor nominal (V = 100 L, "
                       "alimentacion a 350 K y 1 mol/L)"}

    return {"family": "REACTOR",
            "check": "punto nominal de Seborg, conteo de estados, estabilidad y tasa de "
                     "decaimiento frente a la simulacion dinamica (200 reactores al azar y "
                     "barrido nominal)",
            "estados_en_el_punto_nominal": [{"T": T, "cA": cA, "estable": st}
                                            for T, cA, st in nominal],
            "nominal_es_estado_estacionario": ok_a,
            "n_reactores": N, "n_estados": rand["n_estados"],
            "n_reactores_con_tres_estados": rand["n_con_tres_estados"],
            "conteo_igual_al_barrido_independiente": rand["conteo_igual"],
            "estables_que_vuelven": [rand["estables_ok"], rand["estables"]],
            "inestables_que_se_alejan": [rand["inestables_ok"], rand["inestables"]],
            "marginales_excluidos": rand["marginales"],
            "discrepancias": rand["discrepancias"],
            "barrido_nominal": {k: v for k, v in sweep.items()},
            "decaimiento_vs_diferencias_finitas": {"n_estados": n_e, "max_error": err_e},
            "ventanas_de_rechazo_nominal_K": windows,
            "criterio": "(a) nominal a menos de 0.02 K y 0.001 mol/L; (b) conteo igual en los "
                        "200 reactores; (c) estabilidad igual a la simulacion dinamica en "
                        "todos los estados no marginales; (d) lo mismo en el barrido nominal "
                        "de 241 reactores, con al menos 20 de tres estados (anadida tras la "
                        "primera corrida); (e) tasa de decaimiento igual a la de diferencias "
                        "finitas, error < 1e-4 (anadida con el requisito de amortiguamiento)",
            "pass": bool(ok_a and ok_b and ok_c and ok_d and ok_e),
            "_curva": curve}


# ==============================================================================
# FLASH: cierre de Rachford-Rice + consistencia de burbuja + beta monotona
# ==============================================================================
def check_flash() -> dict:
    from la1.portfolio.flash import Z_FEED, _flash, bubble_T

    rng = np.random.default_rng(7)
    worst, n_two_phase = 0.0, 0
    for _ in range(6000):
        z = rng.uniform(0.05, 0.90, 3); z /= z.sum()
        T = rng.uniform(299.5, 340.5); P = rng.uniform(0.5, 3.0)
        beta, x, y = _flash(z, T, P)
        if 0.0 < beta < 1.0:
            n_two_phase += 1
            worst = max(worst, abs(x.sum() - 1.0), abs(y.sum() - 1.0))

    P0 = 1.5
    grid = np.linspace(299.5, 340.5, 200)
    betas = np.array([_flash(Z_FEED, float(t), P0)[0] for t in grid])
    mono = bool(np.all(np.diff(betas) >= -1e-12))

    tb = bubble_T(Z_FEED, P0)
    b_bub = _flash(Z_FEED, tb + 0.05, P0)[0]
    ok = bool(n_two_phase >= 300 and worst < 1e-9 and mono and 0.0 < b_bub < 0.1)
    return {"family": "FLASH",
            "check": "cierre de Rachford-Rice, burbuja y monotonia de beta(T)",
            "n_bifasicos": n_two_phase, "max_error_cierre": float(worst),
            "beta_monotona_en_T": mono, "T_burbuja_K": float(tb),
            "beta_sobre_burbuja": float(b_bub),
            "criterio": "cierre < 1e-9 en >=300 puntos; beta monotona; 0<beta<0.1 sobre burbuja",
            "pass": ok}


# ==============================================================================
# STHE: segunda ley en el rating epsilon-NTU
# ==============================================================================
def check_sthe() -> dict:
    from la1.portfolio.sthe import CASES, _import_sthe
    from la1.sampling import sobol_design

    cfg, sm, _ = _import_sthe()
    db = cfg.DESIGN_BOUNDS
    bounds = np.column_stack([np.asarray(db["lb"], float), np.asarray(db["ub"], float)])

    n_eval, n_viol = 0, 0
    for name in CASES:
        case = getattr(cfg, name)
        xi_0, _, _ = cfg.get_xi_bounds(case)
        th_in, tc_in = float(case["T_h_in_0"]), float(case["T_c_in_0"])
        for xr in sobol_design(bounds, 1024, seed=99):
            try:
                r = sm.sthe_model(xr, xi_0, case)
            except Exception:
                continue
            n_eval += 1
            tol = 1e-9 * max(1.0, th_in)
            if (r["Q"] < -tol or r["T_h_out"] < tc_in - tol or r["T_c_out"] > th_in + tol
                    or r["T_h_out"] > th_in + tol or r["T_c_out"] < tc_in - tol):
                n_viol += 1
    ok = bool(n_viol == 0 and n_eval > 3000)
    return {"family": "STHE",
            "check": "segunda ley en el rating epsilon-NTU (sin cruce de temperaturas, Q>=0)",
            "n_disenos_evaluados": n_eval, "n_violaciones": n_viol,
            "criterio": "cero violaciones sobre 1024 disenos Sobol x 4 casos",
            "pass": ok}


# ==============================================================================
# HEN: cota inferior MILP (artefacto congelado, no se recomputa)
# ==============================================================================
def check_hen() -> dict:
    with open(HERE / "results" / "milp_crosscheck.json") as f:
        d = json.load(f)
    holds = {k: v["bound_holds"] for k, v in d.items()}
    ok = bool(all(holds.values()))
    return {"family": "HEN",
            "check": "minimo muestreado >= optimo MILP de transbordo (3 casos, 4096 puntos c/u)",
            "bound_holds": holds,
            "ratios_muestreado_sobre_milp": {k: round(v["ratio"], 2) for k, v in d.items()},
            "criterio": "cota respetada en 3/3 casos (results/milp_crosscheck.json, congelado)",
            "pass": ok}


# ==============================================================================
# Figura: curva U de COLUMN + estados estacionarios de REACTOR
# ==============================================================================
def make_figure(col: dict, rea: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import la1_style as st
    st.apply()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(st.SI_TEXTWIDTH, 2.7))

    # (a) COLUMN: curva en U del TAC contra R/Rmin, con un recuadro que amplía el mínimo
    r = np.array(col["_curva"]["R_sobre_Rmin"])
    t = np.array(col["_curva"]["TAC"]) / 1e3
    m = r <= 4.0
    i = int(np.argmin(t))
    ax1.axvline(1.0, color=st.MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax1.plot(r[m], t[m], color=st.PROCESS, zorder=3)
    ax1.plot(r[i], t[i], "o", color=st.INK, ms=3.5, zorder=5)
    # el rótulo va a la derecha y por debajo del mínimo, donde la curva no pasa
    ax1.annotate(f"$R^{{*}}\\!/R_{{\\min}}$ = {col['R_opt_sobre_Rmin']:.2f}",
                 xy=(r[i], t[i]), xytext=(6, -4), textcoords="offset points",
                 ha="left", va="top", fontsize=7.5)
    lo, hi = t[m].min(), t[m].max()
    ax1.set_ylim(lo - 0.12 * (hi - lo), hi + 0.04 * (hi - lo))
    ax1.set_xlabel("Reflux ratio $R/R_{\\min}$ (Underwood)")
    ax1.set_ylabel("TAC [kUSD/yr]")
    st.panel(ax1, "a", "COLUMN: textbook optimal reflux")
    ax1.grid(axis="y")

    zx = 1.25                                   # el recuadro va de R/Rmin = 1 a 1.25
    z = r <= zx
    ins = ax1.inset_axes([0.15, 0.56, 0.36, 0.38])
    ins.axvline(1.0, color=st.MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ins.plot(r[z], t[z], color=st.PROCESS, zorder=3)
    ins.plot(r[i], t[i], "o", color=st.INK, ms=3.5, zorder=5)
    zlo, zhi = t[z].min(), t[z].max()
    ins.set_xlim(0.99, zx)
    ins.set_ylim(zlo - 0.10 * (zhi - zlo), zhi + 0.10 * (zhi - zlo))
    ins.tick_params(labelsize=6.5, length=2)
    ins.set_xticks([1.0, 1.1, 1.2])
    ins.locator_params(axis="y", nbins=3)
    for side in ("top", "right"):
        ins.spines[side].set_visible(True)
    for sp in ins.spines.values():
        sp.set_linewidth(0.5)

    # (b) REACTOR: estados estacionarios del CSTR de Seborg contra Tc
    tc = np.array(rea["_curva"]["Tc"])
    tt = np.array(rea["_curva"]["T"])
    es = np.array(rea["_curva"]["estable"], dtype=bool)
    op = np.array(rea["_curva"]["Tc_operable"])
    if op.size:
        # tramos de Tc con un único estado estacionario estable (diseños operables)
        cuts = np.nonzero(np.diff(op) > 0.26)[0]
        for lo_i, hi_i in zip(np.r_[0, cuts + 1], np.r_[cuts, op.size - 1]):
            ax2.axvspan(op[lo_i], op[hi_i], color="#D9E1E8", lw=0, zorder=0)
    ax2.plot(tc[es], tt[es], ".", ms=2.4, color=st.PROCESS, zorder=3)
    ax2.plot(tc[~es], tt[~es], ".", ms=2.4, color=st.SYNTH_DARK, zorder=3)
    ax2.plot([300.0], [350.0], "o", ms=4.5, mfc="white", mew=0.9, color=st.INK, zorder=5)
    ax2.annotate("Nominal point", xy=(300.0, 350.0), xytext=(296.0, 352.0),
                 ha="right", va="center", fontsize=7.5,
                 arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.6,
                                 shrinkA=1, shrinkB=3))
    ax2.set_xlabel("Jacket temperature $T_c$ [K]")
    ax2.set_ylabel("Steady-state $T$ [K]")
    st.panel(ax2, "b", "REACTOR: Seborg CSTR, $V$ = 100 L")
    handles = [Line2D([], [], ls="none", marker="o", ms=3.5, color=st.PROCESS),
               Line2D([], [], ls="none", marker="o", ms=3.5, color=st.SYNTH_DARK),
               Patch(facecolor="#D9E1E8", edgecolor="none")]
    ax2.legend(handles, ["Stable", "Unstable in open loop", "Single stable state"],
               loc="upper left", handlelength=1.0)
    ax2.grid(axis="y")

    fig.tight_layout(w_pad=1.6)
    st.save_fig(fig, "fig_verification_v3", HERE / "figures")


def main() -> None:
    checks = [check_batch(), check_column(), check_column_energy(), check_reactor(),
              check_flash(), check_sthe(), check_hen()]
    col = next(c for c in checks if c["family"] == "COLUMN")
    rea = next(c for c in checks if c["family"] == "REACTOR")
    make_figure(col, rea)

    slim = [{k: v for k, v in c.items() if not k.startswith("_")} for c in checks]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"fecha": "2026-11-14", "script": "run_model_verification.py",
                   "checks": slim, "all_pass": all(c["pass"] for c in checks)}, f,
                  indent=1, ensure_ascii=False)

    w = max(len(c["family"]) for c in checks)
    for c in checks:
        print(f"  {c['family']:<{w}}  {'PASS' if c['pass'] else '** FAIL **'}  {c['check']}")
    if not all(c["pass"] for c in checks):
        raise SystemExit("VERIFICACION FALLIDA — ver JSON")
    print(f"\n{len(checks)}/{len(checks)} PASS -> {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
