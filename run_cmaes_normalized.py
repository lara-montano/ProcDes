"""E — CMA-ES en coordenadas normalizadas (objecion de arbitro: paso inicial).

OBJECION
--------
run_baselines.run_cmaes arranca con UN paso isotropo sigma0 = mediana(ancho)/4
en unidades originales. En STHE, COLUMN y FLASH los anchos de caja difieren en
mas de un orden de magnitud entre variables (cociente max/min de anchos: STHE
222, COLUMN 58, FLASH ~14, REACTOR 7.5; HEN y BATCH 1), mientras que en BBOB
todas las cajas son [-5,5]^d. Si CMA-ES pierde en proceso por esa escala y no
por la estructura de los problemas, el titular no se sostiene.

DISENO PRE-DECLARADO (tarea E, copiado sin cambios)
---------------------------------------------------
Pre-declared design: run CMA-ES in normalized coordinates u in [0,1]^d
(x = lo + u*(hi-lo)), x0 = 0.5, sigma0 = 0.25, bounds [0,1], same seed
(seed+1), same budget and stopping as run_baselines.run_cmaes, on all 168
suite instances with 30 seeds. On BBOB all boxes are [-5,5]^d, so
normalization is an exact rescaling; verify on 24 BBOB instances (all
functions at d=10, iid 1, seeds 0-4) that results coincide with the stored
ones to within floating rounding, and say whether BBOB needs no rerun. Then
recompute process win shares with CMA-ES-normalized replacing CMA-ES (others
unchanged), the cluster Welch contrasts for CMA-ES and PSO, and Kendall tau
without random (same procedure as run_a13_stats.py, fresh
default_rng(20260801)), and per family the median gap of CMA-ES-normalized vs
CMA-ES.

CRITERIOS PRE-DECLARADOS (copiados sin cambios)
-----------------------------------------------
Pre-declared criteria: the scaling of CMA-ES's initial step is judged not to
drive the result if the CMA-ES process share with normalization stays below
50% and the PSO contrast keeps p < 0.05; report the per-family changes
regardless.

OPERACIONALIZACION (fijada ANTES de correr)
-------------------------------------------
- "CMA-ES process share" = proc_frac: fraccion de las 168 instancias ganadas,
  sobre medianas de 30 semillas, credito 1/k ante empates con tolerancia
  1e-9*max(1,|min|) (identico a stats_v3.json a1[o].proc_frac). La media por
  cluster se reporta al lado, pero el criterio usa proc_frac.
- "PSO contrast" = Welch t de la1.stats.welch_t_clusters sobre fracciones de
  victoria por cluster (19 casos base vs 24 funciones BBOB), p bilateral.
- "coincide within floating rounding": |b_norm - b_guardado| /
  max(|b_guardado|, 1e-12) <= 1e-9 en las 120 corridas (24 funciones x 5
  semillas); es el umbral del --smoke de run_v3_baselines.py. Si las 120
  pasan, BBOB no necesita re-corrida.
- Brecha por familia: gap = (best - bk) / max(|bk|, 1e-12), bk = mejor
  conocido por instancia sobre los 7 optimizadores guardados x 30 semillas
  (la referencia de stats_v3 a2_family_gaps); mediana sobre todas las
  corridas (instancias x semillas) de la familia. Secundaria: referencia
  comun que incluye tambien las corridas nuevas.
- tau: con RNG fresco default_rng(20260801) creado justo antes del bootstrap
  de clusters de CADA lectura (B_TAU = 2000), mismo codigo que
  run_a13_stats.py. Para comparar manzanas con manzanas se recalcula tambien
  la lectura con CMA-ES guardado y RNG fresco.

NOTA PREVIA A CORRER (lectura del codigo de pycma 4.4.4, no de resultados)
--------------------------------------------------------------------------
La premisa "normalization is an exact rescaling" en BBOB puede fallar: el
BoundTransform por defecto de pycma usa margenes cuadraticos
al = min(w/2, 0.05*max(1,|lb|)) y au = min(w/2, 0.05*max(1,|ub|))
(cma.transformations.margin_width2), que dependen de |lb| y |ub| y no son
invariantes al mapa afin x = lo + u*w. En [-5,5] el margen es 0.25 en x; en
[0,1] es 0.05 en u = 0.5 en x. La verificacion pre-declarada se corre tal cual
y su resultado se reporta como sale. En proceso esto anade un segundo cambio
al de la escala del paso: con cotas grandes en valor absoluto (temperaturas
290-380 K, 307-341 K) la zona no identidad del transform original ocupa una
fraccion grande del rango; normalizada es 10% para todas las variables.

LECTURAS ADICIONALES (declaradas ANTES de correr, etiquetadas como tales)
------------------------------------------------------------------------
- R-BBOB: si la verificacion BBOB falla, se corre CMA-ES-norm en las 1080
  instancias BBOB x 30 semillas y se recalculan las lecturas y los dos
  criterios con CMA-ES-norm en AMBAS suites. Se reportan las dos lecturas; la
  del diseno (BBOB guardado) es la primaria.
- R-STDS ("CMA-ES-stds"): coordenadas originales, sigma0 = mediana(w)/4 y
  CMA_stds = w/mediana(w). El paso inicial por coordenada es w_i/4, igual que
  en el diseno normalizado, pero los margenes del BoundTransform son los de
  las corridas guardadas. Separa el efecto de la escala del paso del efecto de
  los margenes. En BBOB los anchos son iguales y CMA_stds = 1; se verifica en
  la misma muestra de 120 corridas.
- Re-corrida instrumentada de CMA-ES guardado ("CMA-ES") en las 168 x 30 y en
  la muestra BBOB: registra evaluaciones usadas y motivo de parada, y debe
  reproducir bit a bit los valores guardados (regla 4 de la tarea).
  CAMBIO 2026-10-30 10:15, ANTES de analizar resultado alguno: la maquina
  esta compartida (carga ~25 en 8 nucleos) y las corridas van ~3x mas lentas
  que lo cronometrado. Se reordena por prioridad: (1) muestra BBOB de
  verificacion, (2) CMA-ES-norm en las 168 (diseno), (3) R-BBOB si la
  verificacion falla, (4) R-STDS al final, y se omite si no cabe. La
  re-corrida completa de CMA-ES guardado en proceso se abandona: la regla 4
  queda cubierta por --smoke (21 corridas en 7 instancias, bit a bit) y por
  las filas ya escritas (9 instancias HEN_5H5C d=75, base + v00-v07, x 30)
  y la muestra BBOB.
  CAMBIO 2026-10-30 10:35, conocido SOLO el resultado de la verificacion BBOB
  (falla) y ningun resultado de proceso: la carga subio a ~170 y la R-BBOB
  completa (1080 x 30) no cabe en el presupuesto de ~90 min. Orden nuevo:
  R-STDS primero; despues R-BBOB REDUCIDA a la instancia-transformacion 1
  (216 instancias = 24 funciones x 9 dims, x 30 semillas; es la suite
  congelada original), etiquetada "R-BBOB-i1". Lectura R-BBOB-i1: proceso con
  CMA-ES-norm contra BBOB i1 con CMA-ES guardado y contra BBOB i1 con
  CMA-ES-norm; la diferencia entre ambas aisla el efecto del lado BBOB. Si
  tampoco cabe, se reporta como no corrida.
  CAMBIO 2026-10-30 10:45 (mismo estado de conocimiento: ningun resultado de
  proceso analizado): las corridas van ~6.5x mas lentas que lo cronometrado.
  R-STDS se corre SOLO en las familias con anchos desiguales (STHE, COLUMN,
  FLASH, REACTOR; 114 instancias). En HEN y BATCH todos los anchos son
  iguales, CMA_stds = 1 exacto y la variante ES el algoritmo guardado (ya
  probado bit a bit en las 120 corridas BBOB, donde tambien CMA_stds = 1); se
  verifica ademas en HEN_2H2C y BATCH_P5, semillas 0-2, y para la lectura se
  usan las corridas guardadas de CMA-ES en esas dos familias, declarandolo.
  NOTA 2026-10-30 (verificacion independiente): tras la prueba en seco de las
  10:46 tambien se corrigio el bootstrap de tau para replicar el consumo de RNG
  de run_a13_stats.py (la prueba daba 37/38 en la reproduccion de stats_v3), y
  esa prueba ya mostraba resultados reales parciales de STHE y BATCH. Ningun
  criterio cambio; C1 y C2 no dependen de tau.
- Control de identidad HEN: las cajas HEN son [0,1]^d, asi que la corrida
  normalizada ES la guardada; se espera igualdad bit a bit.
- Reproduccion de stats_v3.json con CMA-ES guardado (fracciones, Welch,
  permutacion, IC bootstrap, tau e IC replicando el consumo de RNG de
  run_a13_stats.py, brechas por familia) para probar que el codigo de
  analisis es el mismo.

Salidas: results/v3/cmaes_normalized_30seeds.csv (corridas nuevas) y
results/v3/cmaes_normalized.json (numeros citables). No modifica nada mas.

Uso:
  ~/.venvs/la1/bin/python run_cmaes_normalized.py --smoke    # regla 4, sin escribir
  ~/.venvs/la1/bin/python run_cmaes_normalized.py            # corridas + analisis
  ~/.venvs/la1/bin/python run_cmaes_normalized.py --analyze  # solo analisis
"""
from __future__ import annotations

# Fijar hilos BLAS ANTES de numpy (incidente 2026-07-31, ver run_v3_baselines).
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("PYTHONHASHSEED", "12345")

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT_CSV = V3 / "cmaes_normalized_30seeds.csv"
MARGIN_CSV = V3 / "cmaes_normalized_margin_check.csv"   # diagnostico de margen (120 corridas)
OUT_JSON = V3 / "cmaes_normalized.json"
N_SEEDS = 30
N_WORKERS = 3
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
FAMS = ("sthe", "hen", "column", "reactor", "flash", "batch")
BBOB_DIMS = (4, 5, 6, 8, 10, 12, 20, 27, 75)
BBOB_IIDS = (1, 2, 3, 4, 5)
CHECK_D, CHECK_IID, CHECK_SEEDS = 10, 1, (0, 1, 2, 3, 4)
TOL_REL = 1e-9
B_TAU = 2000
SEED_RNG = 20260801
V_REF, V_NORM, V_STDS = "CMA-ES", "CMA-ES-norm", "CMA-ES-stds"
COLS = ("instance", "domain", "d", "budget", "optimizer", "seed", "best",
        "n_evals", "stop")


# =============================================================================
# Variantes de CMA-ES. Las tres usan make_objective de run_baselines (mismo
# contador, recorte a la caja y barrera) y el MISMO bucle que run_cmaes.
# =============================================================================

def _loop(es, obj, st, budget):
    """Bucle de run_cmaes con el mismo orden de llamadas:
    `while not es.stop() and st["n"] < budget`. Devuelve el motivo de parada."""
    while True:
        s = es.stop()
        if s:
            return "|".join(sorted(s.keys()))
        if st["n"] >= budget:
            return "budget"
        xs = es.ask()
        es.tell(xs, [obj(x) for x in xs])


def run_cmaes_ref(inst, budget, seed):
    """Copia instrumentada de run_baselines.run_cmaes (debe dar lo guardado)."""
    import cma
    import run_baselines as rb
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    x0 = (lo + hi) / 2.0
    sigma = float(np.median(hi - lo) / 4.0)
    try:
        es = cma.CMAEvolutionStrategy(
            x0, sigma, {"bounds": [list(lo), list(hi)], "seed": seed + 1,
                        "maxfevals": budget, "verbose": -9})
        stop = _loop(es, f, st, budget)
    except Exception as e:                      # mismo try/except que run_cmaes
        stop = f"exception:{type(e).__name__}"
    return st["best"], st["n"], stop


def run_cmaes_norm(inst, budget, seed):
    """Diseno pre-declarado: u en [0,1]^d, x = lo + u*(hi-lo), x0=0.5, sigma0=0.25."""
    import cma
    import run_baselines as rb
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    w = hi - lo
    d = inst.d

    def g(u):
        return f(lo + np.asarray(u, float) * w)

    try:
        es = cma.CMAEvolutionStrategy(
            np.full(d, 0.5), 0.25, {"bounds": [[0.0] * d, [1.0] * d],
                                    "seed": seed + 1, "maxfevals": budget,
                                    "verbose": -9})
        stop = _loop(es, g, st, budget)
    except Exception as e:
        stop = f"exception:{type(e).__name__}"
    return st["best"], st["n"], stop


def run_cmaes_stds(inst, budget, seed):
    """Lectura adicional R-STDS: coordenadas y margenes originales, paso w_i/4."""
    import cma
    import run_baselines as rb
    f, st = rb.make_objective(inst, budget)
    lo, hi = inst.bounds[:, 0], inst.bounds[:, 1]
    w = hi - lo
    x0 = (lo + hi) / 2.0
    sigma = float(np.median(hi - lo) / 4.0)          # identico a run_cmaes
    stds = list(w / float(np.median(w)))
    try:
        es = cma.CMAEvolutionStrategy(
            x0, sigma, {"bounds": [list(lo), list(hi)], "seed": seed + 1,
                        "maxfevals": budget, "verbose": -9,
                        "CMA_stds": stds})
        stop = _loop(es, f, st, budget)
    except Exception as e:
        stop = f"exception:{type(e).__name__}"
    return st["best"], st["n"], stop


VARIANTS = {V_REF: run_cmaes_ref, V_NORM: run_cmaes_norm, V_STDS: run_cmaes_stds}


# =============================================================================
# Tareas
# =============================================================================

def _load_instance(task):
    if task["kind"] == "bbob":
        from la1.portfolio.bbob import load_bbob
        return load_bbob(task["fid"], task["d"], task["iid"])
    from run_v3_baselines import _family_map
    return _family_map(task["family"])[task["name"]]


def run_task(task: dict) -> tuple[dict, list[tuple]]:
    import run_baselines as rb
    inst = _load_instance(task)
    b = rb.budget_for(inst.d)
    fn = VARIANTS[task["optimizer"]]
    rows = []
    for seed in task["seeds"]:
        best, n, stop = fn(inst, b, seed)
        rows.append((task["name"], inst.domain, inst.d, b, task["optimizer"],
                     seed, float(best), int(n), stop))
    return task, rows


def process_names() -> list[tuple[str, str]]:
    from run_v3_baselines import _family_map
    out = []
    for fam in FAMS:
        out += [(fam, n) for n in _family_map(fam)]
    return out


def _cost(task) -> float:
    """Costo relativo estimado (solo para ordenar; pesados primero)."""
    if task["kind"] == "bbob":
        return 0.006 * task["d"] + 0.03
    per = {"batch": 0.8, "sthe": 0.4, "flash": 0.14, "reactor": 0.1,
           "column": 0.05}
    return per.get(task["family"], 0.011 * task.get("d", 8))


def _load_done() -> set[tuple[str, str, int]]:
    if not OUT_CSV.exists() or OUT_CSV.stat().st_size == 0:
        return set()
    df = pd.read_csv(OUT_CSV, float_precision="round_trip")
    return set(zip(df.instance, df.optimizer, df.seed.astype(int)))


STDS_FAMS = ("sthe", "column", "flash", "reactor")       # anchos desiguales
STDS_ID_SAMPLE = {"HEN_2H2C": "hen", "BATCH_P5": "batch"}  # identidad, semillas 0-2
STDS_ID_SEEDS = [0, 1, 2]


def tasks_process(done, variants, fams=FAMS, names=None, seeds_all=None) -> list[dict]:
    from run_v3_baselines import _family_map
    t = []
    seeds_all = list(range(N_SEEDS)) if seeds_all is None else seeds_all
    for fam, n in process_names():
        if fam not in fams or (names is not None and n not in names):
            continue
        d = _family_map(fam)[n].d
        for v in variants:
            seeds = [s for s in seeds_all if (n, v, s) not in done]
            if seeds:
                t.append({"kind": "process", "family": fam, "name": n, "d": d,
                          "optimizer": v, "seeds": seeds})
    return t


def tasks_check(done) -> list[dict]:
    t = []
    for fid in range(1, 25):
        name = f"BBOB_f{fid:02d}_i{CHECK_IID}_d{CHECK_D}"
        for v in (V_REF, V_NORM, V_STDS):
            seeds = [s for s in CHECK_SEEDS if (name, v, s) not in done]
            if seeds:
                t.append({"kind": "bbob", "fid": fid, "iid": CHECK_IID,
                          "d": CHECK_D, "name": name, "optimizer": v,
                          "seeds": seeds})
    return t


def tasks_bbob_full(done, iids=BBOB_IIDS) -> list[dict]:
    t = []
    for fid in range(1, 25):
        for iid in iids:
            for d in BBOB_DIMS:
                name = f"BBOB_f{fid:02d}_i{iid}_d{d}"
                seeds = [s for s in range(N_SEEDS)
                         if (name, V_NORM, s) not in done]
                if seeds:
                    t.append({"kind": "bbob", "fid": fid, "iid": iid, "d": d,
                              "name": name, "optimizer": V_NORM,
                              "seeds": seeds})
    return t


def run_pool(tasks: list[dict], label: str) -> None:
    tasks = sorted(tasks, key=lambda t: -_cost(t) * len(t["seeds"]))
    print(f"[{label}] tareas pendientes: {len(tasks)}", flush=True)
    if not tasks:
        return
    new = not OUT_CSV.exists() or OUT_CSV.stat().st_size == 0
    fh = open(OUT_CSV, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(COLS)
    t0, ndone = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for fut in as_completed(futs):
            _, rows = fut.result()
            wr.writerows(rows)
            fh.flush()
            ndone += 1
            if ndone % 50 == 0 or ndone == len(tasks):
                el = time.time() - t0
                eta = el / ndone * (len(tasks) - ndone)
                print(f"  [{label}] {ndone}/{len(tasks)}  {el/60:.1f} min  "
                      f"ETA {eta/60:.1f} min", flush=True)
    fh.close()


# =============================================================================
# Regla 4: la copia instrumentada reproduce lo guardado bit a bit
# =============================================================================

SMOKE_SAMPLE = [("process", "sthe", "STHE_CASE1"), ("process", "hen", "HEN_2H2C"),
                ("process", "column", "COL_EASY"), ("process", "reactor", "CSTR_N2"),
                ("process", "flash", "FLASH_S2"), ("process", "batch", "BATCH_P5"),
                ("bbob", None, "BBOB_f16_i1_d12")]
SMOKE_SEEDS = [0, 1, 2]


def smoke() -> dict:
    pr = pd.read_csv(V3 / "baselines_process_30seeds.csv", float_precision="round_trip")
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv", float_precision="round_trip")
    n_ok, n_tot, lines = 0, 0, []
    for kind, fam, name in SMOKE_SAMPLE:
        task = ({"kind": "bbob", "fid": 16, "iid": 1, "d": 12, "name": name,
                 "optimizer": V_REF, "seeds": SMOKE_SEEDS} if kind == "bbob" else
                {"kind": "process", "family": fam, "name": name,
                 "optimizer": V_REF, "seeds": SMOKE_SEEDS})
        _, rows = run_task(task)
        src = bb if kind == "bbob" else pr
        for r in rows:
            ref = src[(src.instance == name) & (src.optimizer == "CMA-ES") &
                      (src.seed == r[5])]["best"]
            assert len(ref) == 1, (name, r[5])
            same = bool(r[6] == float(ref.iloc[0]))
            n_ok += same
            n_tot += 1
            lines.append(f"  [{'OK ' if same else 'DIFF'}] {name:18s} seed={r[5]} "
                         f"rerun={r[6]!r} guardado={float(ref.iloc[0])!r} "
                         f"n_evals={r[7]} stop={r[8]}")
    print("SMOKE regla 4: CMA-ES instrumentado vs guardado (igualdad exacta)")
    print("\n".join(lines))
    print(f"SMOKE: {n_ok}/{n_tot} identicos -> {'PASS' if n_ok == n_tot else 'FAIL'}")
    return {"sample": [n for _, _, n in SMOKE_SAMPLE], "seeds": SMOKE_SEEDS,
            "n_identical": n_ok, "n": n_tot, "pass": n_ok == n_tot}


# =============================================================================
# Analisis (mismo codigo que run_a13_stats.py donde aplica)
# =============================================================================

def frac_wins(med):
    """Copia literal de run_a13_stats.frac_wins (credito 1/k ante empates)."""
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    return W.div(W.sum(axis=1), axis=0)


def _clusters(Wp, Wb):
    clus_p = Wp.index.str.split("_v").str[0]
    clus_b = Wb.index.str.extract(r"BBOB_(f\d+)_", expand=False)
    return clus_p, clus_b


def _tau(x, y):
    from scipy import stats as sps
    return float(sps.kendalltau(x, y).statistic)


def tau_block(Wp, Wb, clus_p, clus_b, rng) -> dict:
    """A2 tau de run_a13_stats.py (mismo bootstrap de clusters, B_TAU=2000)."""
    shares_p = np.array([Wp[o].mean() for o in OPTS])
    shares_b = np.array([Wb[o].mean() for o in OPTS])
    mask_nr = np.array([o != "random" for o in OPTS])
    t_all, t_nr = _tau(shares_p, shares_b), _tau(shares_p[mask_nr], shares_b[mask_nr])
    pc, bc = np.array(sorted(set(clus_p))), np.array(sorted(set(clus_b)))
    gp = {c: Wp[clus_p == c] for c in pc}          # mismos sub-DataFrames
    gb = {c: Wb[clus_b == c] for c in bc}
    taus = np.empty(B_TAU)
    for i in range(B_TAU):
        cp = rng.choice(pc, len(pc)); cb = rng.choice(bc, len(bc))
        wpb = pd.concat([gp[c] for c in cp])
        wbb = pd.concat([gb[c] for c in cb])
        sp = wpb.mean().reindex(OPTS).to_numpy()[mask_nr]
        sb = wbb.mean().reindex(OPTS).to_numpy()[mask_nr]
        taus[i] = _tau(sp, sb)
    ci = [float(np.quantile(taus, q)) for q in (0.025, 0.975)]
    band = ("inversion" if t_nr <= 0 else
            "weak transfer" if t_nr < 0.6 else "partial transfer")
    return {"tau_with_random": t_all, "tau_no_random": t_nr,
            "ci95_no_random": ci, "predeclared_band": band,
            "shares_proc": dict(zip(OPTS, map(float, shares_p))),
            "shares_bbob": dict(zip(OPTS, map(float, shares_b)))}


def reading(med_p, med_b, label: str) -> dict:
    """Fracciones, Welch por cluster (los 7; CMA-ES y PSO son los pedidos),
    permutacion studentizada de verificacion (RNG fresco por contraste) y tau
    con RNG fresco default_rng(20260801)."""
    from la1.stats import studentized_permutation, welch_t_clusters
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)
    clus_p, clus_b = _clusters(Wp, Wb)
    assert clus_p.nunique() == 19 and clus_b.nunique() == 24
    a1 = {}
    for o in OPTS:
        wp = pd.Series(Wp[o].values, index=clus_p)
        wb = pd.Series(Wb[o].values, index=clus_b)
        pp = wp.groupby(level=0).mean().values
        pb = wb.groupby(level=0).mean().values
        a1[o] = {"proc_frac": float(Wp[o].mean()), "bbob_frac": float(Wb[o].mean()),
                 "proc_cluster_mean": float(pp.mean()),
                 "bbob_cluster_mean": float(pb.mean()),
                 "welch": welch_t_clusters(pp, pb)}
        if o in ("CMA-ES", "PSO"):
            a1[o]["stud_perm_verif"] = studentized_permutation(
                pp, pb, n_perm=10_000, rng=np.random.default_rng(SEED_RNG))
    tau = tau_block(Wp, Wb, clus_p, clus_b, np.random.default_rng(SEED_RNG))
    out = {"label": label, "a1": a1, "tau": tau,
           "ties": {"process": int((Wp.max(axis=1) < 1.0).sum()),
                    "bbob": int((Wb.max(axis=1) < 1.0).sum())},
           "pso_beats_cmaes_process": int((med_p["PSO"] < med_p["CMA-ES"]).sum())}
    c1 = a1["CMA-ES"]["proc_frac"]
    c2 = a1["PSO"]["welch"]["p"]
    out["criteria"] = {
        "C1_cmaes_proc_share": c1, "C1_threshold": 0.5, "C1_pass": bool(c1 < 0.5),
        "C2_pso_welch_p": c2, "C2_threshold": 0.05, "C2_pass": bool(c2 < 0.05),
        "verdict": ("step scaling judged NOT to drive the result"
                    if (c1 < 0.5 and c2 < 0.05) else
                    "criteria NOT met: step scaling may drive the result")}
    print(f"\n[{label}] CMA-ES proc {c1:.4f} bbob {a1['CMA-ES']['bbob_frac']:.4f} "
          f"Welch p {a1['CMA-ES']['welch']['p']:.3e} | PSO proc "
          f"{a1['PSO']['proc_frac']:.4f} bbob {a1['PSO']['bbob_frac']:.4f} "
          f"Welch p {c2:.3e} | tau_nr {tau['tau_no_random']:+.3f} "
          f"IC[{tau['ci95_no_random'][0]:+.3f},{tau['ci95_no_random'][1]:+.3f}] "
          f"-> {out['criteria']['verdict']}")
    return out


def replay_stats_v3(med_p, med_b, ref: dict) -> dict:
    """Reproduce stats_v3.json con CMA-ES guardado, replicando el consumo del
    RNG de run_a13_stats.py (A1 de los 7 optimizadores, luego tau)."""
    from la1.stats import (cluster_bootstrap_diff, studentized_permutation,
                           welch_t_clusters)
    Wp, Wb = frac_wins(med_p), frac_wins(med_b)
    clus_p, clus_b = _clusters(Wp, Wb)
    rng = np.random.default_rng(SEED_RNG)
    checks = {}
    for o in OPTS:
        wp = pd.Series(Wp[o].values, index=clus_p)
        wb = pd.Series(Wb[o].values, index=clus_b)
        pp = wp.groupby(level=0).mean().values
        pb = wb.groupby(level=0).mean().values
        wgt = welch_t_clusters(pp, pb)
        stu = studentized_permutation(pp, pb, n_perm=10_000, rng=rng)
        cw, cn = wp.groupby(level=0).sum().values, wp.groupby(level=0).count().values
        bw, bn = wb.groupby(level=0).sum().values, wb.groupby(level=0).count().values
        boo = cluster_bootstrap_diff(cw, cn, bw, bn, n_boot=10_000, rng=rng)
        r = ref["a1"][o]
        checks[o] = {
            "proc_frac": float(Wp[o].mean()) == r["proc_frac"],
            "bbob_frac": float(Wb[o].mean()) == r["bbob_frac"],
            "welch_p": wgt["p"] == r["welch"]["p"],
            "stud_perm_p": stu["p"] == r["stud_perm"]["p"],
            "boot_ci": [boo["lo"], boo["hi"]] == r["boot_ci_descr"]}
    tau = tau_block(Wp, Wb, clus_p, clus_b, rng)
    rt = ref["a2_tau"]
    checks["tau"] = {"tau_with_random": tau["tau_with_random"] == rt["tau_with_random"],
                     "tau_no_random": tau["tau_no_random"] == rt["tau_no_random"],
                     "ci95_no_random": tau["ci95_no_random"] == rt["ci95_no_random"]}
    flat = [v for d in checks.values() for v in d.values()]
    return {"all_identical": bool(all(flat)), "n_checks": len(flat),
            "n_identical": int(sum(flat)), "detail": checks}


def diag_margin_matched(sto_cb: pd.DataFrame) -> dict:
    """DIAGNOSTICO ANADIDO DESPUES de que la verificacion BBOB fallara
    (2026-10-30 10:18; no es criterio ni lectura del diseno). Repite la
    muestra de 120 corridas con CMA-ES-norm pero con el margen del
    BoundTransform igualado al de las corridas guardadas: en [-5,5] el margen
    es 0.25 en x = 0.025 en u. Si asi coincide con lo guardado, la diferencia
    se debe a los margenes y no al redondeo del mapa afin."""
    # (2026-10-30, auditoria) las 120 corridas se guardan en MARGIN_CSV la primera
    # vez; --analyze las lee de ahi y no vuelve a correr optimizadores.
    if MARGIN_CSV.exists():
        diag = pd.read_csv(MARGIN_CSV, float_precision="round_trip")
        assert len(diag) == 24 * len(CHECK_SEEDS), len(diag)
    else:
        import cma.transformations as ts
        from la1.portfolio.bbob import load_bbob
        import run_baselines as rb
        orig = ts.linquad_margin_width
        ts.linquad_margin_width = lambda bound: 0.025
        rows = []
        try:
            for fid in range(1, 25):
                inst = load_bbob(fid, CHECK_D, CHECK_IID)
                b = rb.budget_for(inst.d)
                for s in CHECK_SEEDS:
                    best, _, _ = run_cmaes_norm(inst, b, s)
                    rows.append((f"BBOB_f{fid:02d}_i{CHECK_IID}_d{CHECK_D}", s, float(best)))
        finally:
            ts.linquad_margin_width = orig
        diag = pd.DataFrame(rows, columns=["instance", "seed", "best"])
        diag.to_csv(MARGIN_CSV, index=False)
    m = diag.merge(sto_cb, on=["instance", "seed"], how="left")
    rel = (m.best - m.stored).abs() / m.stored.abs().clip(lower=1e-12)
    return {"label": "diagnostic added after the BBOB check failed (not pre-declared)",
            "margin_u": 0.025, "n": int(len(m)),
            "n_identical": int((m.best == m.stored).sum()),
            "n_within_1e-9": int((rel <= TOL_REL).sum()),
            "max_rel_diff": float(rel.max()), "median_rel_diff": float(rel.median())}


def family_of(names: pd.Series) -> pd.Series:
    return names.str.split("_").str[0].replace({"COL": "COLUMN", "CSTR": "REACTOR"})


def box_geometry(base_names) -> dict:
    """Cociente de anchos, sigma0/w_i y fraccion no identidad del BoundTransform."""
    import cma.transformations as ts
    from run_v3_baselines import _family_map
    allm = {}
    for fam in FAMS:
        allm.update(_family_map(fam))
    out = {}
    for n in base_names:
        b = allm[n].bounds
        lo, hi = b[:, 0], b[:, 1]
        w = hi - lo
        al = np.array([min(w[i] / 2, ts.linquad_margin_width(lo[i])) for i in range(len(w))])
        au = np.array([min(w[i] / 2, ts.linquad_margin_width(hi[i])) for i in range(len(w))])
        frac = np.minimum(1.0, (al + au) / w)
        s0 = float(np.median(w) / 4.0)
        out[n] = {"d": int(len(w)), "width_ratio_max_min": float(w.max() / w.min()),
                  "sigma0_over_width_min": float((s0 / w).min()),
                  "sigma0_over_width_max": float((s0 / w).max()),
                  "orig_nonidentity_frac_min": float(frac.min()),
                  "orig_nonidentity_frac_median": float(np.median(frac)),
                  "orig_nonidentity_frac_max": float(frac.max()),
                  "norm_nonidentity_frac": 0.1, "norm_sigma0_over_width": 0.25}
    return out


def analyze() -> None:
    from scipy import stats as sps
    t_an = time.time()
    ref_json = json.loads((V3 / "stats_v3.json").read_text())
    pr_all = pd.read_csv(V3 / "baselines_process_30seeds.csv", float_precision="round_trip")
    pr = pr_all[~pr_all.instance.str.startswith("HENYG")]
    bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv", float_precision="round_trip")
    new = pd.read_csv(OUT_CSV, float_precision="round_trip")
    assert pr.instance.nunique() == 164 and bb.instance.nunique() == 1080
    out: dict = {
        "date": "2026-10-30", "task": "E (referee: CMA-ES initial step scaling)",
        "design": "CMA-ES in u in [0,1]^d, x=lo+u*(hi-lo), x0=0.5, sigma0=0.25, "
                  "bounds [0,1], seed+1, budget clip(100d,[1000,5000]), "
                  "stopping as run_baselines.run_cmaes; 164 instances x 30 seeds",
        "criteria": "C1: CMA-ES-norm process share (proc_frac) < 0.50; "
                    "C2: PSO cluster Welch p < 0.05 (both -> step scaling judged "
                    "not to drive the result); per-family changes reported regardless",
        "csv": os.path.relpath(OUT_CSV, HERE), "n_seeds": N_SEEDS,
        "env": {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__,
                "cma": __import__("cma").__version__,
                "scipy": __import__("scipy").__version__}}

    key = ["instance", "seed"]
    sto_c = pr[pr.optimizer == "CMA-ES"][key + ["best"]].rename(columns={"best": "stored"})
    sto_cb = bb[bb.optimizer == "CMA-ES"][key + ["best"]].rename(columns={"best": "stored"})

    # ---------- comprobaciones ----------
    def cmp(rows, ref):
        m = rows.merge(ref, on=key, how="left")
        assert m.stored.notna().all()
        rel = (m.best - m.stored).abs() / m.stored.abs().clip(lower=1e-12)
        return m, rel

    chk = {}
    r_ref = new[(new.optimizer == V_REF) & new.instance.isin(pr.instance.unique())]
    m, rel = cmp(r_ref, sto_c)
    chk["rerun_stored_process"] = {
        "n": int(len(m)), "n_identical": int((m.best == m.stored).sum()),
        "max_rel_diff": float(rel.max())}
    r_hen = new[(new.optimizer == V_NORM) & new.instance.str.startswith("HEN_")]
    m, rel = cmp(r_hen, sto_c)
    chk["hen_identity_norm"] = {
        "n": int(len(m)), "n_identical": int((m.best == m.stored).sum()),
        "max_rel_diff": float(rel.max())}
    chkn = new.instance.str.match(rf"BBOB_f\d+_i{CHECK_IID}_d{CHECK_D}$") & \
        new.seed.isin(CHECK_SEEDS)
    bbob_eq = {}
    for v in (V_REF, V_NORM, V_STDS):
        m, rel = cmp(new[chkn & (new.optimizer == v)], sto_cb)
        assert len(m) == 24 * len(CHECK_SEEDS), (v, len(m))
        e = {"n": int(len(m)), "n_identical": int((m.best == m.stored).sum()),
             "n_within_1e-9": int((rel <= TOL_REL).sum()),
             "max_rel_diff": float(rel.max()), "median_rel_diff": float(rel.median()),
             "n_lower_than_stored": int((m.best < m.stored).sum()),
             "n_higher_than_stored": int((m.best > m.stored).sum())}
        if v == V_NORM:
            fun = m.instance.str.extract(r"(f\d+)", expand=False)
            agg = m.assign(fun=fun, rel=rel.values).groupby("fun").agg(
                max_rel=("rel", "max"),
                n_lower=("best", lambda s: int((s < m.loc[s.index, "stored"]).sum())))
            e["by_function"] = {k: {"max_rel": float(r.max_rel), "n_lower_of_5": int(r.n_lower)}
                                for k, r in agg.iterrows()}
            # medianas de 5 semillas por funcion: norm vs guardado
            med5 = m.groupby("instance")[["best", "stored"]].median()
            e["median5_norm_lower"] = int((med5.best < med5.stored).sum())
            e["median5_norm_higher"] = int((med5.best > med5.stored).sum())
        e["pass_within_rounding"] = bool(e["n_within_1e-9"] == e["n"])
        bbob_eq[v] = e
    chk["bbob_equivalence_check"] = bbob_eq
    bbob_needs_rerun = not bbob_eq[V_NORM]["pass_within_rounding"]
    chk["bbob_needs_rerun"] = bool(bbob_needs_rerun)
    if bbob_needs_rerun:
        chk["diag_margin_matched_bbob_check"] = diag_margin_matched(sto_cb)
        print("diagnostico margen igualado:", chk["diag_margin_matched_bbob_check"])
    out["checks"] = chk
    print("checks:", json.dumps({k: v for k, v in chk.items()
                                 if k != "bbob_equivalence_check"}, indent=1))
    print("BBOB check:", {v: {k: bbob_eq[v][k] for k in ("n", "n_identical",
          "n_within_1e-9", "max_rel_diff")} for v in bbob_eq})

    # ---------- medianas por instancia ----------
    med_p0 = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    med_b0 = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    newp = new[new.instance.isin(med_p0.index)]
    # filas R-STDS en HEN/BATCH (muestra 0-2 y las 8 HEN d=75 de la primera
    # tanda): solo verificacion de identidad con lo guardado
    is_id = (newp.optimizer == V_STDS) & \
        family_of(newp.instance).isin(["HEN", "BATCH"]).values
    ids = newp[is_id]
    if len(ids):
        m_id, rel_id = cmp(ids[key + ["best"]], sto_c)
        chk["stds_identity_hen_batch_sample"] = {
            "instances": sorted(ids.instance.unique()),
            "n": int(len(m_id)), "n_identical": int((m_id.best == m_id.stored).sum()),
            "max_rel_diff": float(rel_id.max())}
    newp = newp[~is_id]
    assert (newp.groupby(["instance", "optimizer"]).seed.nunique() == N_SEEDS).all()
    cnt = newp.groupby("optimizer").instance.nunique()
    assert cnt.get(V_NORM, 0) == 164, "CMA-ES-norm incompleto en proceso"
    fam_up = {"sthe": "STHE", "column": "COLUMN", "flash": "FLASH", "reactor": "REACTOR"}
    stds_names = [n for n in med_p0.index
                  if family_of(pd.Series([n])).iloc[0] in {fam_up[f] for f in STDS_FAMS}]
    st_rows = newp[newp.optimizer == V_STDS]
    sid = chk.get("stds_identity_hen_batch_sample", {"n": 0, "n_identical": -1})
    id_ok = bool(sid["n"] >= 6 and sid["n_identical"] == sid["n"] and
                 set(STDS_ID_SAMPLE) <= set(sid.get("instances", [])))
    has_stds = bool(set(stds_names) <= set(st_rows.instance) and id_ok)
    newp_real = newp.copy()                      # sin sustituciones (diagnostico de parada)
    if has_stds:
        # HEN y BATCH: CMA_stds = 1 => variante = algoritmo guardado (por construccion)
        sub = pr[(pr.optimizer == "CMA-ES") &
                 ~pr.instance.isin(stds_names)].assign(optimizer=V_STDS)
        newp = pd.concat([newp, sub], ignore_index=True)
    else:
        newp = newp[newp.optimizer != V_STDS]       # parcial: no se usa
    med_new = newp.groupby(["instance", "optimizer"]).best.median().unstack()
    VX = [V_NORM] + ([V_STDS] if has_stds else [])
    out["coverage"] = {
        "process_instances_by_variant_run": {k: int(v) for k, v in cnt.items()},
        "R_STDS_run_instances": len(set(stds_names) & set(st_rows.instance)),
        "R_STDS_usable": has_stds,
        "R_STDS_hen_batch_source": ("stored CMA-ES runs: equal widths give CMA_stds = 1, "
                                    "the stored algorithm by construction; verified on "
                                    "the HEN_2H2C/BATCH_P5 sample and on 120 BBOB runs")}

    out["stats_v3_reproduction"] = replay_stats_v3(med_p0, med_b0, ref_json)
    print("reproduccion stats_v3:", out["stats_v3_reproduction"]["n_identical"], "/",
          out["stats_v3_reproduction"]["n_checks"])

    def swap(med, col):
        m2 = med.copy()
        m2["CMA-ES"] = col.reindex(m2.index)
        assert m2["CMA-ES"].notna().all()
        return m2

    med_p_norm = swap(med_p0, med_new[V_NORM])
    med_p_stds = swap(med_p0, med_new[V_STDS]) if has_stds else None

    readings = {}
    readings["baseline_stored_fresh_rng"] = reading(
        med_p0, med_b0, "CMA-ES guardado, tau con RNG fresco (referencia)")
    readings["primary_norm_process_bbob_stored"] = reading(
        med_p_norm, med_b0, "PRIMARIA: CMA-ES-norm en proceso, BBOB guardado")
    if has_stds:
        readings["additional_R_STDS_process_bbob_stored"] = reading(
            med_p_stds, med_b0, "ADICIONAL R-STDS: CMA-ES-stds en proceso, BBOB guardado")
    else:
        readings["additional_R_STDS_process_bbob_stored"] = {
            "status": f"omitida por presupuesto de computo: {int(cnt.get(V_STDS, 0))}/164 instancias"}
    newb = new[(new.optimizer == V_NORM) & new.instance.isin(med_b0.index)]
    full_b = newb.groupby("instance").seed.nunique()
    if bbob_needs_rerun and len(full_b) == 1080 and (full_b == N_SEEDS).all():
        med_bn = newb.groupby("instance").best.median()
        med_b_norm = swap(med_b0, med_bn)
        readings["additional_R_BBOB_norm_both_suites"] = reading(
            med_p_norm, med_b_norm, "ADICIONAL R-BBOB: CMA-ES-norm en ambas suites")
        # cuanto cambia CMA-ES en BBOB por la normalizacion (descriptivo)
        rb_ = pd.DataFrame({"norm": med_bn, "stored": med_b0["CMA-ES"]})
        tol = 1e-9 * np.maximum(1.0, rb_.min(axis=1).abs())
        dd = rb_.norm - rb_.stored
        out["bbob_norm_vs_stored_medians"] = {
            "n": int(len(rb_)), "norm_lower": int((dd < -tol).sum()),
            "norm_higher": int((dd > tol).sum()), "tie": int((dd.abs() <= tol).sum())}
    elif bbob_needs_rerun:
        readings["additional_R_BBOB_norm_both_suites"] = {
            "status": f"no corrida completa: {int((full_b == N_SEEDS).sum())} instancias "
                      "BBOB con CMA-ES-norm x 30 semillas"}
        i1 = med_b0.index[med_b0.index.str.contains("_i1_")]
        done_i1 = full_b.reindex(i1)
        if len(i1) == 216 and (done_i1 == N_SEEDS).all():
            med_bn1 = newb[newb.instance.isin(i1)].groupby("instance").best.median()
            med_b1 = med_b0.loc[i1]
            readings["additional_R_BBOB_i1_bbob_stored"] = reading(
                med_p_norm, med_b1, "ADICIONAL R-BBOB-i1: CMA-ES-norm en proceso, BBOB i1 guardado")
            readings["additional_R_BBOB_i1_norm_both_suites"] = reading(
                med_p_norm, swap(med_b1, med_bn1),
                "ADICIONAL R-BBOB-i1: CMA-ES-norm en proceso y en BBOB i1")
            rb_ = pd.DataFrame({"norm": med_bn1, "stored": med_b1["CMA-ES"]})
            tol = 1e-9 * np.maximum(1.0, rb_.min(axis=1).abs())
            dd = rb_.norm - rb_.stored
            out["bbob_i1_norm_vs_stored_medians"] = {
                "n": int(len(rb_)), "norm_lower": int((dd < -tol).sum()),
                "norm_higher": int((dd > tol).sum()), "tie": int((dd.abs() <= tol).sum())}
        else:
            readings["additional_R_BBOB_i1"] = {
                "status": f"no corrida: {int((done_i1 == N_SEEDS).sum())}/216 instancias i1"}
    # (2026-10-30, verificacion independiente) el veredicto citable es solo el de la
    # lectura primaria; en la referencia no aplica y en las adicionales se etiqueta.
    for k, r in readings.items():
        if "criteria" not in r:
            continue
        if k == "baseline_stored_fresh_rng":
            r["criteria"]["verdict"] = "not applicable (reference reading, no rescaling)"
        elif k.startswith("additional"):
            r["criteria"]["verdict"] = ("additional reading, not the pre-declared test: "
                                        + r["criteria"]["verdict"])
    out["readings"] = readings
    out["primary_verdict"] = readings["primary_norm_process_bbob_stored"]["criteria"]

    # ---------- por familia ----------
    fam_i = pd.Series(family_of(pd.Series(med_p0.index)).values, index=med_p0.index)
    bk = pr.groupby("instance").best.min()
    newp_v = newp[newp.optimizer.isin(VX)]
    bk_all = pd.concat([bk, newp_v.groupby("instance").best.min()], axis=1).min(axis=1)

    def gap_rows(df, ref):
        r = df.instance.map(ref)
        return (df.best - r) / r.abs().clip(lower=1e-12)

    runs = pd.concat([pr[pr.optimizer.isin(["CMA-ES", "PSO"])], newp_v])
    runs = runs.assign(fam=family_of(runs.instance).values)
    g1 = runs.assign(gap=gap_rows(runs, bk).values)
    g2 = runs.assign(gap=gap_rows(runs, bk_all).values)
    fg1 = g1.groupby(["fam", "optimizer"]).gap.median().unstack()
    fg2 = g2.groupby(["fam", "optimizer"]).gap.median().unstack()
    # comprobacion: la fila CMA-ES guardado reproduce a2_family_gaps
    repro_gap = all(round(float(fg1.loc[f, "CMA-ES"]), 4) ==
                    ref_json["a2_family_gaps"]["CMA-ES"][f] for f in fg1.index)
    Wp0, Wpn = frac_wins(med_p0), frac_wins(med_p_norm)
    Wps = frac_wins(med_p_stds) if has_stds else None

    def h2h(a, b):
        tol = 1e-9 * np.maximum(1.0, np.minimum(a, b).abs())
        d_ = a - b
        return {"better": int((d_ < -tol).sum()), "worse": int((d_ > tol).sum()),
                "tie": int((d_.abs() <= tol).sum())}

    dgap = {v: (med_new[v].reindex(med_p0.index) - med_p0["CMA-ES"]) /
            bk.reindex(med_p0.index).abs().clip(lower=1e-12) for v in VX}
    per_fam = {}
    for f in sorted(fam_i.unique()):
        ix = fam_i.index[fam_i == f]
        r = {"n_instances": int(len(ix)),
             "median_gap_statsv3_ref": {v: float(fg1.loc[f, v])
                                        for v in ["CMA-ES"] + VX + ["PSO"]},
             "median_gap_common_ref": {v: float(fg2.loc[f, v])
                                       for v in ["CMA-ES"] + VX + ["PSO"]},
             "win_share_cmaes": {"stored": float(Wp0.loc[ix, "CMA-ES"].mean()),
                                 "norm": float(Wpn.loc[ix, "CMA-ES"].mean())},
             "win_share_pso": {"stored": float(Wp0.loc[ix, "PSO"].mean()),
                               "with_norm": float(Wpn.loc[ix, "PSO"].mean())},
             "h2h_instance_medians_norm_vs_stored": h2h(
                 med_new.loc[ix, V_NORM], med_p0.loc[ix, "CMA-ES"]),
             "h2h_instance_medians_norm_vs_pso": h2h(
                 med_new.loc[ix, V_NORM], med_p0.loc[ix, "PSO"]),
             "median_instance_gap_change_norm": float(dgap[V_NORM].loc[ix].median())}
        if has_stds:
            r["win_share_cmaes"]["stds"] = float(Wps.loc[ix, "CMA-ES"].mean())
            r["win_share_pso"]["with_stds"] = float(Wps.loc[ix, "PSO"].mean())
            r["h2h_instance_medians_stds_vs_stored"] = h2h(
                med_new.loc[ix, V_STDS], med_p0.loc[ix, "CMA-ES"])
            r["median_instance_gap_change_stds"] = float(dgap[V_STDS].loc[ix].median())
        per_fam[f] = r
    out["per_family"] = per_fam
    out["per_family_meta"] = {
        "gap": "(best - bk)/max(|bk|,1e-12), median over runs (instances x seeds)",
        "statsv3_ref": "bk = min over stored 7 optimizers x 30 seeds",
        "common_ref": "bk = min over stored runs plus the new variant runs " + "+".join(VX),
        "stored_cmaes_row_reproduces_a2_family_gaps": bool(repro_gap),
        "h2h_tie_rule": "|a-b| <= 1e-9*max(1,min(|a|,|b|)); better = lower median",
        "gap_change": "(median_variant - median_stored)/|bk_statsv3|, median over instances"}
    out["overall_h2h_instance_medians"] = {
        f"{v}_vs_stored": h2h(med_new[v].reindex(med_p0.index), med_p0["CMA-ES"])
        for v in VX}

    # exploratorio: Wilcoxon sobre los 19 clusters (media del cambio de brecha)
    clu = pd.Series(med_p0.index.str.split("_v").str[0], index=med_p0.index)
    expl = {}
    for lab, dg in dgap.items():
        cm = dg.groupby(clu).mean()
        nz = cm[cm != 0]
        wx = sps.wilcoxon(cm.values) if len(nz) > 0 else None
        if wx is not None:
            r = nz.abs().rank()
            rbc = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
        expl[lab] = {"n_clusters": int(len(cm)), "n_nonzero": int(len(nz)),
                     "median_cluster_gap_change": float(cm.median()),
                     "n_improved": int((cm < 0).sum()), "n_worsened": int((cm > 0).sum()),
                     "wilcoxon_stat": None if wx is None else float(wx.statistic),
                     "wilcoxon_p": None if wx is None else float(wx.pvalue),
                     "rank_biserial": None if wx is None else rbc,
                     "by_cluster": {k: float(v) for k, v in cm.items()}}
    out["exploratory_cluster_gap_change"] = expl
    out["exploratory_note"] = ("Wilcoxon signed-rank (two-sided, zero_method=wilcox) on the "
                               "19 base-case cluster means of the instance gap change; "
                               "negative = variant better than stored CMA-ES. Exploratory.")

    # ---------- diagnostico de parada ----------
    stopd = {}
    for v in [V_REF] + VX:
        rr = newp_real[newp_real.optimizer == v]
        if rr.empty:
            continue
        rr = rr.assign(fam=family_of(rr.instance).values,
                       early=(rr.n_evals < rr.budget))
        stopd[v] = {"early_frac_by_family": {k: float(x) for k, x in
                                             rr.groupby("fam").early.mean().items()},
                    "early_frac_all": float(rr.early.mean()),
                    "stop_reasons": {k: int(x) for k, x in rr.stop.value_counts().items()}}
    out["stop_diagnostics_process"] = stopd

    # DESCRIPTIVO anadido DESPUES de ver resultados (2026-10-30 11:15): corridas
    # que nunca salen de la barrera 1e12 (ningun punto con objetivo). Explica
    # cambios grandes de brecha (p.ej. COL_HARD_v01/v06); no es criterio.
    import run_baselines as rb
    bar = pd.concat([pr[pr.optimizer.isin(["CMA-ES", "PSO"])],
                     newp[newp.optimizer.isin(VX)]])
    bar = bar.assign(fam=family_of(bar.instance).values, hit=bar.best >= rb.BARRIER)
    med_hit = bar.groupby(["instance", "optimizer"]).best.median().unstack() >= rb.BARRIER
    out["barrier_descriptive_post_hoc"] = {
        "label": "descriptive, added after seeing results; barrier = run_baselines.BARRIER",
        "run_frac_by_family": {o: {f: float(x) for f, x in
                                   bar[bar.optimizer == o].groupby("fam").hit.mean().items()}
                               for o in ["CMA-ES"] + VX + ["PSO"]},
        "n_runs_at_barrier": {o: int(bar[bar.optimizer == o].hit.sum())
                              for o in ["CMA-ES"] + VX + ["PSO"]},
        "instances_with_median_at_barrier": {
            o: sorted(med_hit.index[med_hit[o]].tolist()) for o in ["CMA-ES"] + VX + ["PSO"]}}

    base = sorted(n for n in med_p0.index if "_v" not in n)
    assert len(base) == 19
    geo = box_geometry(base)
    out["box_geometry_base_cases"] = geo
    out["box_geometry_bbob"] = {"bounds": [-5, 5], "orig_margin_x": 0.25,
                                "norm_margin_x": 0.5,
                                "orig_nonidentity_frac": 0.05,
                                "norm_nonidentity_frac": 0.1}
    # (2026-10-30) sin tiempos de reloj en el JSON: make reproduce debe ser idempotente
    print(f"analisis: {time.time() - t_an:.1f} s")
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\npor familia (mediana de brecha, ref stats_v3):")
    for f, r in per_fam.items():
        g = r["median_gap_statsv3_ref"]
        print(f"  {f:8s} CMA-ES {g['CMA-ES']:.4f}  norm {g['CMA-ES-norm']:.4f}  "
              f"stds {g.get('CMA-ES-stds', float('nan')):.4f}  PSO {g['PSO']:.4f} | share CMA "
              f"{r['win_share_cmaes']['stored']:.3f}->{r['win_share_cmaes']['norm']:.3f} "
              f"(stds {r['win_share_cmaes'].get('stds', float('nan')):.3f}) | "
              f"h2h norm {r['h2h_instance_medians_norm_vs_stored']}")
    print(f"\n{os.path.relpath(OUT_JSON, HERE)} escrito")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--skip-stds", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true",
                    help="solo al reanudar: la regla 4 ya se probo con --smoke")
    ap.add_argument("--rbbob-iids", default="1,2,3,4,5")
    args = ap.parse_args()
    if args.smoke:
        s = smoke()
        sys.exit(0 if s["pass"] else 1)
    if not args.analyze:
        s = {"pass": True} if args.skip_smoke else smoke()
        if not s["pass"]:
            print("ALTO: la copia instrumentada no reproduce lo guardado (regla 4)")
            sys.exit(1)
        V3.mkdir(parents=True, exist_ok=True)
        names = {n for _, n in process_names()}
        pr = pd.read_csv(V3 / "baselines_process_30seeds.csv", float_precision="round_trip")
        assert names == set(pr.instance[~pr.instance.str.startswith("HENYG")])
        run_pool(tasks_check(_load_done()), "verif-BBOB")
        run_pool(tasks_process(_load_done(), (V_NORM,)), "norm-proceso")
        # verificacion BBOB pre-declarada -> decide la re-corrida R-BBOB
        bb = pd.read_csv(V3 / "baselines_bbob5_30seeds.csv", float_precision="round_trip")
        new = pd.read_csv(OUT_CSV, float_precision="round_trip")
        c = new[(new.optimizer == V_NORM) &
                new.instance.str.match(rf"BBOB_f\d+_i{CHECK_IID}_d{CHECK_D}$") &
                new.seed.isin(CHECK_SEEDS)]
        m = c.merge(bb[bb.optimizer == "CMA-ES"][["instance", "seed", "best"]],
                    on=["instance", "seed"], suffixes=("", "_st"))
        rel = (m.best - m.best_st).abs() / m.best_st.abs().clip(lower=1e-12)
        ok = bool(len(m) == 120 and (rel <= TOL_REL).all())
        print(f"verificacion BBOB: {int((rel <= TOL_REL).sum())}/{len(m)} dentro de "
              f"1e-9 (max rel {rel.max():.3e}) -> "
              f"{'sin re-corrida' if ok else 'R-BBOB: re-corrida completa'}", flush=True)
        if not args.skip_stds:
            run_pool(tasks_process(_load_done(), (V_STDS,), fams=("hen", "batch"),
                                   names=set(STDS_ID_SAMPLE), seeds_all=STDS_ID_SEEDS)
                     + tasks_process(_load_done(), (V_STDS,), fams=STDS_FAMS), "R-STDS")
        if not ok:
            iids = tuple(int(i) for i in args.rbbob_iids.split(","))
            run_pool(tasks_bbob_full(_load_done(), iids), f"R-BBOB-i{args.rbbob_iids}")
    analyze()


if __name__ == "__main__":
    main()
