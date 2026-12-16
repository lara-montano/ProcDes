"""SENSIBILIDAD 6 — Mecanismo del cargo fijo en las redes de intercambio (HEN).

Anadida el 2026-11-13, DESPUES de conocer los resultados principales y los cinco
analisis de sensibilidad del 2026-10-30. No es confirmatoria.

OBJECION DEL ARBITRO
--------------------
El manuscrito reporta que PSO con proyeccion conserva ventaja sobre toda
variante de CMA-ES en las dos redes mayores (3H3C, d=27; 5H5C, d=75) y que en
la red menor (2H2C, d=8) los siete metodos quedan dentro de 1.5 %. No dice por
que. El evaluador (`la1/portfolio/hen.py`) cobra un cargo fijo Cf por cada
intercambiador cuya carga supera EPS_Q = 1e-6, y por cada intercambiador de
servicio cuyo residuo supera EPS_Q. Un match solo se elimina, y un servicio
solo se evita, con la coordenada EXACTAMENTE en una cota (0: sin match; 1:
carga admisible completa, que deja el residuo en cero). La proyeccion de PSO
produce esas coordenadas exactas; la transformacion de cotas de pycma y el
remuestreo de DE casi nunca. Ademas Cf vale 100 en 2H2C y 5500 y 8000 en las
dos redes mayores. La hipotesis es que la "excepcion HEN" es ese cargo fijo
combinado con la regla de frontera.

Lo unico observado antes de escribir este archivo: una sonda de 5 semillas con
la configuracion ALMACENADA (sin ningun brazo nuevo), en la que el mejor punto
de PSO en 5H5C tiene 39 coordenadas en 0 y 26 en 1 de 75. Ningun brazo de los
de abajo se habia corrido.

DISENO (escrito antes de correr)
--------------------------------
Casos: los tres casos base HEN con la codificacion de la suite (penalizada).
Semillas 0..29, presupuesto estandar, mismos optimizadores y reglas de parada
que las corridas principales. Optimizadores: PSO con proyeccion (almacenado),
PSO con reflexion (`run_pso_boundary.run_pso_bh`), CMA-ES (almacenado) y DE
(almacenado).

Brazos:
  stored      caso sin cambios. Verificacion: debe reproducir, con igualdad
              exacta, los valores de baselines_process_30seeds.csv (PSO, CMA-ES,
              DE) y de pso_reflect_30seeds.csv (PSO con reflexion).
  cf0         el mismo caso con Cf = 0 (procesos y servicios). El peso de
              penalizacion se recalcula con la regla de la suite.
  saturating  costos almacenados; cada coordenada pasa por
              phi(x) = clip((x - 0.1) / 0.8, 0, 1) antes de evaluarse: el 10 %
              inferior de su rango significa "sin match" y el 10 % superior
              "carga admisible completa". Las coordenadas exactas en la cota
              dejan de ser necesarias para eliminar una unidad.
  cf5500      solo 2H2C: Cf = 5500, el valor de 3H3C (direccion inversa).

Por corrida se guarda el mejor valor, el numero de unidades con cargo fijo en
el mejor punto (intercambiadores de proceso mas de servicio), el numero de
coordenadas exactamente en 0 y en 1 (tolerancia 1e-9) y la penalizacion.

Medida: exceso de un optimizador sobre PSO con proyeccion en un caso y brazo,
E = mediana(mejor del optimizador) / mediana(mejor de PSO con proyeccion) - 1,
medianas sobre las 30 semillas.

CRITERIOS (escritos antes de correr)
------------------------------------
K1  The fixed charge is judged to carry the advantage of projected PSO on a
    network if, with Cf = 0, the excess of CMA-ES over projected PSO falls
    below half of its stored value. Read on 3H3C and on 5H5C separately.
K2  The exact-bound requirement is judged to carry it on a network if, under
    the saturating encoding, the excess of CMA-ES over projected PSO falls
    below half of its stored value. Same reading for reflected PSO.
K3  Reverse direction: on 2H2C with Cf = 5500, the excess of CMA-ES over
    projected PSO exceeds 0.05.
Every arm is reported whatever the outcome. If K1 and K2 both fail on a
network, the manuscript must not attribute the advantage there to the fixed
charge.

Salidas: results/v3/hen_fixed_charge_runs.csv, results/v3/hen_fixed_charge.json.

PARTE B — LECTURA A NIVEL DE SUITE (anadida el 2026-11-13, despues de conocer
el resultado de la parte A y ANTES de correr nada de la parte B)
------------------------------------------------------------------------------
La parte A paso K1 y K2 en las dos redes mayores y fallo K3. Falta medir cuanto
del contraste de suite descansa en ese mecanismo.

Diseno: las 27 instancias HEN de la suite (3 casos base y sus 24 variantes) con
la codificacion `saturating` de la parte A; los siete optimizadores de las
corridas principales, semillas 0..29, presupuesto estandar. Lectura: esas
corridas sustituyen a las 27 instancias HEN almacenadas y las demas instancias
de proceso y BBOB quedan como estan (`run_sensitivity_extras.reading`, el mismo
codigo de las lecturas del 2026-10-30).

Criterio (escrito antes de correr): the exact-bound requirement of the HEN
encoding is judged not to drive the suite contrast if, with the saturating
encoding replacing the 27 HEN instances, the process share of PSO stays above
20% and the confirmatory contrast keeps p < 0.05; otherwise the manuscript
must report that the PSO result depends on how exchanger deletion is encoded.
Es el espejo del criterio de `run_pso_boundary.py`.

Salidas de la parte B: results/v3/hen_saturating_30seeds.csv y la clave
`suite_reading` de hen_fixed_charge.json.
Uso: ~/.venvs/la1/bin/python run_hen_fixed_charge.py --suite

NOTA DE EJECUCION (2026-11-13)
------------------------------
La primera corrida termino las 1 200 optimizaciones y se detuvo en la
verificacion del brazo `stored`, antes de escribir el JSON: 301 de 360 valores
"diferian" de los almacenados en la ultima cifra (hasta 3.1e-16 relativo). El
error estaba en la verificacion y no en las corridas: los CSV almacenados se
leian con el lector por defecto de pandas, que no redondea correctamente y
desplaza una unidad en la ultima cifra en parte de los valores. Leidos con
`float_precision="round_trip"`, los 360 valores del brazo `stored` son
IDENTICOS (==) a los almacenados, que es lo que el diseno exigia. Se corrigio
la lectura y se analizo el CSV de esa misma primera corrida; ninguna
optimizacion se repitio. Diseno, brazos y criterios K1 a K3 no cambiaron.
Durante unos minutos este archivo tuvo una nota que atribuia la diferencia a
una falta de reproducibilidad de las corridas y relajaba la verificacion a
1e-12; esa nota era erronea y se retiro al encontrar la causa.
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT_CSV = V3 / "hen_fixed_charge_runs.csv"
OUT_JSON = V3 / "hen_fixed_charge.json"

CASES = ("2H2C", "3H3C", "5H5C")
ARMS = {"2H2C": ("stored", "cf0", "saturating", "cf5500"),
        "3H3C": ("stored", "cf0", "saturating"),
        "5H5C": ("stored", "cf0", "saturating")}
OPTS = ("PSO", "PSO-reflect", "CMA-ES", "DE")
N_SEEDS = 30
N_WORKERS = 8
SAT_LO, SAT_SPAN = 0.1, 0.8
TOL_EXACT = 1e-9
RT = dict(float_precision="round_trip")   # el lector por defecto de pandas no es exacto
COLS = ("case", "arm", "optimizer", "seed", "best", "n_units", "n_zero",
        "n_one", "d", "penalty", "fixed_cost")


def phi(x: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(x, float) - SAT_LO) / SAT_SPAN, 0.0, 1.0)


def build(short: str, arm: str):
    """Instancia del brazo y un evaluador de descomposicion del costo."""
    from la1.portfolio import hen
    from la1.portfolio.live import LiveInstance

    cs = hen._import_cases()
    case = cs.get_case(short)
    if arm == "cf0":
        case["costs"]["Cf"] = 0.0
    elif arm == "cf5500":
        case["costs"]["Cf"] = 5500.0
    d = case["nH"] * case["nC"] * case["K"]
    tac0, _ = hen._evaluate(np.zeros(d), case, lam=0.0)
    lam = hen.PENALTY_FACTOR * float(tac0)            # regla de la suite
    mapx = phi if arm == "saturating" else (lambda x: np.asarray(x, float))

    def fn(x):
        return hen._evaluate(mapx(x), case, lam)

    inst = LiveInstance(
        name=f"HEN_{short}", domain="HEN",
        bounds=np.column_stack([np.zeros(d), np.ones(d)]),
        var_names=tuple(f"x{i}" for i in range(d)), var_types=("cont",) * d,
        source=f"run_hen_fixed_charge: {short}, brazo {arm}", fn=fn)

    c_unit, c_zero = copy.deepcopy(case), copy.deepcopy(case)
    c_unit["costs"]["Cf"], c_zero["costs"]["Cf"] = 1.0, 0.0

    def decompose(x):
        z = mapx(x)
        nofix, _ = hen._evaluate(z, c_zero, 0.0)
        unit, _ = hen._evaluate(z, c_unit, 0.0)
        nopen, _ = hen._evaluate(z, case, 0.0)
        full, _ = hen._evaluate(z, case, lam)
        n_units = int(round(unit - nofix))
        return {"n_units": n_units, "penalty": float(full - nopen),
                "fixed_cost": float(case["costs"]["Cf"] * n_units),
                "n_zero": int(np.count_nonzero(z <= TOL_EXACT)),
                "n_one": int(np.count_nonzero(z >= 1.0 - TOL_EXACT))}

    return inst, decompose


def run_task(task: tuple) -> list[tuple]:
    import run_baselines as rb
    import run_pso_boundary as rpb

    short, arm, opt = task
    inst, decompose = build(short, arm)
    budget = rb.budget_for(inst.d)
    rpb._patch_rb()                      # rb.run_* registran el argmin
    rows = []
    for seed in range(N_SEEDS):
        if opt == "PSO-reflect":
            best = rpb.run_pso_bh(inst, budget, seed, "reflect")
        else:
            best = rb.OPTIMIZERS[opt](inst, budget, seed)
        st = rpb._LAST["st"]
        x = st["xbest"]
        assert x is not None and float(st["best"]) == float(best)
        dec = decompose(x)
        rows.append((short, arm, opt, seed, float(best), dec["n_units"],
                     dec["n_zero"], dec["n_one"], inst.d, dec["penalty"],
                     dec["fixed_cost"]))
    return rows


def run_all() -> pd.DataFrame:
    tasks = [(c, a, o) for c in CASES for a in ARMS[c] for o in OPTS]
    tasks.sort(key=lambda t: -{"2H2C": 8, "3H3C": 27, "5H5C": 75}[t[0]])
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            print(f"  [{k:2d}/{len(tasks)}] {futs[fut]}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows, columns=COLS).sort_values(
        ["case", "arm", "optimizer", "seed"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, float_format="%.17g")
    return df


def verify_stored(df: pd.DataFrame) -> dict:
    """El brazo `stored` debe reproducir las corridas almacenadas, con ==."""
    base = pd.read_csv(V3 / "baselines_process_30seeds.csv", **RT)
    refl = pd.read_csv(V3 / "pso_reflect_30seeds.csv", **RT)
    out = {}
    for opt in OPTS:
        src = refl if opt == "PSO-reflect" else base
        if opt != "PSO-reflect":
            src = src[src.optimizer == opt]
        n_ok = n_tot = 0
        worst = 0.0
        for c in CASES:
            got = df[(df.case == c) & (df.arm == "stored") &
                     (df.optimizer == opt)].set_index("seed").best
            ref = src[src.instance == f"HEN_{c}"].set_index("seed").best
            assert len(ref) == N_SEEDS, (opt, c, len(ref))
            g, r = got.sort_index().values, ref.sort_index().values
            n_tot += N_SEEDS
            n_ok += int((g == r).sum())
            worst = max(worst, float(np.max(np.abs(g - r) / np.abs(r))))
        out[opt] = {"identical": n_ok, "runs": n_tot, "max_rel_diff": worst}
    return out


def analyze(df: pd.DataFrame) -> dict:
    res: dict = {"date": "2026-11-13", "n_seeds": N_SEEDS,
                 "role": "sensibilidad anadida tras conocer resultados; no confirmatoria",
                 "saturating_map": f"clip((x - {SAT_LO}) / {SAT_SPAN}, 0, 1)",
                 "verification_stored": verify_stored(df)}
    ver = res["verification_stored"]
    assert all(v["identical"] == v["runs"] for v in ver.values()), ver

    g = df.groupby(["case", "arm", "optimizer"])
    med = g.best.median().unstack()
    units = g.n_units.median().unstack()
    zeros = (g.n_zero.mean() / g.d.first()).unstack()
    ones = (g.n_one.mean() / g.d.first()).unstack()
    pen = g.penalty.median().unstack()
    excess = med.div(med["PSO"], axis=0) - 1.0

    cells = {}
    for (c, a), row in med.iterrows():
        cells[f"{c}|{a}"] = {
            "median_best": {o: float(row[o]) for o in OPTS},
            "excess_over_pso": {o: float(excess.loc[(c, a), o]) for o in OPTS},
            "median_units": {o: float(units.loc[(c, a), o]) for o in OPTS},
            "mean_frac_exact_zero": {o: float(zeros.loc[(c, a), o]) for o in OPTS},
            "mean_frac_exact_one": {o: float(ones.loc[(c, a), o]) for o in OPTS},
            "median_penalty": {o: float(pen.loc[(c, a), o]) for o in OPTS}}
    res["cells"] = cells

    crit = {}
    for c in ("3H3C", "5H5C"):
        e0 = float(excess.loc[(c, "stored"), "CMA-ES"])
        e_cf0 = float(excess.loc[(c, "cf0"), "CMA-ES"])
        e_sat = float(excess.loc[(c, "saturating"), "CMA-ES"])
        r0 = float(excess.loc[(c, "stored"), "PSO-reflect"])
        r_sat = float(excess.loc[(c, "saturating"), "PSO-reflect"])
        crit[c] = {
            "cmaes_excess_stored": e0, "cmaes_excess_cf0": e_cf0,
            "cmaes_excess_saturating": e_sat,
            "K1_fixed_charge_carries": bool(e_cf0 < 0.5 * e0),
            "K2_exact_bound_carries_cmaes": bool(e_sat < 0.5 * e0),
            "reflect_excess_stored": r0, "reflect_excess_saturating": r_sat,
            "K2_exact_bound_carries_reflect": bool(r_sat < 0.5 * r0)}
    e_rev = float(excess.loc[("2H2C", "cf5500"), "CMA-ES"])
    crit["2H2C"] = {
        "cmaes_excess_stored": float(excess.loc[("2H2C", "stored"), "CMA-ES"]),
        "cmaes_excess_cf5500": e_rev, "K3_reverse_direction": bool(e_rev > 0.05)}
    res["criteria"] = crit

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n=== mediana del mejor valor ===")
    print(med.to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\n=== exceso sobre PSO con proyeccion ===")
    print(excess.to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\n=== unidades con cargo fijo en el mejor punto (mediana) ===")
    print(units.to_string(float_format=lambda v: f"{v:.0f}"))
    print("\n=== fraccion media de coordenadas exactamente en 0 / en 1 ===")
    print(zeros.to_string(float_format=lambda v: f"{v:.3f}"))
    print(ones.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== criterios ===")
    print(json.dumps(crit, indent=2))
    return res


# ======================================================================
# PARTE B: lectura a nivel de suite con la codificacion saturating
# ======================================================================
OUT_SUITE = V3 / "hen_saturating_30seeds.csv"
SUITE_OPTS = ("PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random")


def suite_task(task: tuple) -> list[tuple]:
    import run_baselines as rb
    from run_v3_baselines import _family_map

    name, opt = task
    inst = _family_map("hen")[name]
    inner = inst.fn
    inst.fn = lambda x, _f=inner: _f(phi(x))        # codificacion saturating
    budget = rb.budget_for(inst.d)
    return [(name, "HEN", inst.d, budget, opt, seed,
             float(rb.OPTIMIZERS[opt](inst, budget, seed)))
            for seed in range(N_SEEDS)]


def run_suite() -> pd.DataFrame:
    from run_v3_baselines import _family_map

    names = sorted(_family_map("hen"))
    assert len(names) == 27, len(names)
    d_of = {n: _family_map("hen")[n].d for n in names}
    tasks = sorted(((n, o) for n in names for o in SUITE_OPTS),
                   key=lambda t: -d_of[t[0]])
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(suite_task, t): t for t in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            if k % 20 == 0 or k == len(tasks):
                print(f"  [{k:3d}/{len(tasks)}] ({(time.time() - t0) / 60:.1f} min)",
                      flush=True)
    df = pd.DataFrame(rows, columns=["instance", "domain", "d", "budget",
                                     "optimizer", "seed", "best"])
    df = df.sort_values(["instance", "optimizer", "seed"]).reset_index(drop=True)
    df.to_csv(OUT_SUITE, index=False, float_format="%.17g")
    return df


def analyze_suite(df: pd.DataFrame) -> dict:
    import run_sensitivity_extras as se

    new = df[["instance", "optimizer", "seed", "best"]]
    assert new.instance.nunique() == 27
    assert (new.groupby(["instance", "optimizer"]).seed.nunique() == N_SEEDS).all()
    keep = se.pr[~se.pr.instance.isin(set(new.instance))]
    df_p = pd.concat([keep, new], ignore_index=True)
    assert df_p.instance.nunique() == 164
    stored = se.reading(se.pr, se.bb, "corridas principales")
    r = se.reading(df_p, se.bb, "HEN con codificacion saturating; resto guardado")
    med = se.medians(new)
    W = se.frac_wins(med)
    med0 = se.medians(se.pr[se.pr.instance.isin(set(new.instance))])
    W0 = se.frac_wins(med0)
    out = {
        "label": r["label"],
        "share_process": r["share_process"],
        "share_process_stored": stored["share_process"],
        "hen_family_share": {o: float(W[o].mean()) for o in se.OPTS},
        "hen_family_share_stored": {o: float(W0[o].mean()) for o in se.OPTS},
        "welch_pso": r["welch"]["PSO"], "welch_cmaes": r["welch"]["CMA-ES"],
        "welch_pso_stored": stored["welch"]["PSO"],
        "welch_family_unit": r["welch_family_unit"],
        "tau_no_random": r["tau_no_random"],
        "tau_ci95_no_random_fresh_rng": r["tau_ci95_no_random_fresh_rng"],
        "tau_band": r["tau_band"],
        "mean_rank": r["mean_rank"],
        "wilcoxon_gap_pso_cmaes_base": r["wilcoxon_gap_pso_cmaes_base"],
        "pso_median_below_cmaes": r["pso_median_below_cmaes"],
        "criterion": {
            "pso_share_above_0.20": bool(r["share_process"]["PSO"] > 0.20),
            "contrast_p_below_0.05": bool(r["welch"]["PSO"]["p"] < 0.05)},
    }
    out["criterion"]["passes"] = bool(out["criterion"]["pso_share_above_0.20"] and
                                      out["criterion"]["contrast_p_below_0.05"])
    res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    res["suite_reading"] = out
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--suite-analyze", action="store_true")
    args = ap.parse_args()
    if args.suite or args.suite_analyze:
        df = pd.read_csv(OUT_SUITE, **RT) if args.suite_analyze else run_suite()
        analyze_suite(df)
        return
    df = pd.read_csv(OUT_CSV, **RT) if args.analyze else run_all()
    analyze(df)


if __name__ == "__main__":
    main()
