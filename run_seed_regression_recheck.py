"""Recomprobacion de la regresion de semillas: la diferencia esta en el archivo.

`run_seed_regression.py` encuentra que DE, PSO, Nelder-Mead y la busqueda
aleatoria coinciden bit a bit con la corrida de 10 semillas solo en parte de
las filas, y que el resto difiere en la ultima cifra. Este script prueba la
causa: `run_baselines_extend.py` y `rerun_de.py` leyeron `results/baselines.csv`
con el lector por defecto de pandas, que no redondea correctamente, y lo
reescribieron. Las corridas son deterministas.

Muestra (fijada antes de correr): las 54 instancias HEN y BATCH de la suite,
unicas familias de proceso cuyas filas de 10 semillas no se regeneraron, por
{PSO, random, DE, NelderMead} y semillas 0 a 9: 2 160 corridas con el arnes
guardado. Cada valor en memoria se compara con el archivo de 30 semillas y con
el de 10, ambos leidos con float_precision="round_trip".

Uso:
  ~/.venvs/la1/bin/python run_seed_regression_recheck.py            # corre y analiza
  ~/.venvs/la1/bin/python run_seed_regression_recheck.py --analyze  # desde el CSV
Salidas: results/v3/seed_regression_recheck_runs.csv y
         results/v3/seed_regression_recheck.json
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT_CSV = V3 / "seed_regression_recheck_runs.csv"
OUT_JSON = V3 / "seed_regression_recheck.json"
OPTS = ("PSO", "random", "DE", "NelderMead")
FAMS = ("hen", "batch")
RT = dict(float_precision="round_trip")
KEY = ["instance", "optimizer", "seed"]


def task(t):
    import run_baselines as rb
    from run_v3_baselines import _family_map
    fam, name, opt = t
    inst = _family_map(fam)[name]
    return [(name, opt, s, float(rb.OPTIMIZERS[opt](inst, rb.budget_for(inst.d), s)))
            for s in range(10)]


def run() -> pd.DataFrame:
    from run_v3_baselines import _family_map
    tasks = [(f, n, o) for f in FAMS for n in sorted(_family_map(f)) for o in OPTS]
    assert len(tasks) == 54 * len(OPTS), len(tasks)
    with ProcessPoolExecutor(8) as ex:
        rows = [r for out in ex.map(task, tasks) for r in out]
    df = pd.DataFrame(rows, columns=KEY + ["rerun"]).sort_values(KEY).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, float_format="%.17g")
    return df


def analyze(df: pd.DataFrame) -> dict:
    v30 = pd.read_csv(V3 / "baselines_process_30seeds.csv", **RT)[KEY + ["best"]]
    v10 = pd.read_csv(HERE / "results" / "baselines.csv", **RT)[KEY + ["best"]]
    m = (df.merge(v30.rename(columns={"best": "v30"}), on=KEY)
           .merge(v10.rename(columns={"best": "v10"}), on=KEY))
    assert len(m) == len(df) == 2160, (len(m), len(df))
    out = {"date": "2026-11-13", "script": "run_seed_regression_recheck.py",
           "sample": "54 instancias HEN y BATCH x {PSO, random, DE, NelderMead} x semillas 0-9",
           "n_runs": int(len(m)),
           "rerun_equals_30seed_file": int((m.rerun == m.v30).sum()),
           "rerun_equals_10seed_file": int((m.rerun == m.v10).sum()),
           "frac_equal_10seed_file": float((m.rerun == m.v10).mean()),
           "max_rel_diff_rerun_vs_10seed_file": float(
               ((m.rerun - m.v10).abs() / m.v10.abs()).max()),
           "by_optimizer": {o: {"n": int((m.optimizer == o).sum()),
                                "equals_30": int(((m.rerun == m.v30) & (m.optimizer == o)).sum()),
                                "equals_10": int(((m.rerun == m.v10) & (m.optimizer == o)).sum())}
                            for o in OPTS},
           "lossy_readers": ["run_baselines_extend.py: pd.read_csv(csv_path)",
                             "rerun_de.py: pd.read_csv(RESULTS / 'baselines.csv')"]}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "lossy_readers"}, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze(pd.read_csv(OUT_CSV, **RT) if a.analyze else run())
