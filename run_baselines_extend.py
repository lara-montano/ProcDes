"""Lote final: SA y GA sobre las tres colecciones, SIN re-correr los 5 previos.

Los cinco optimizadores originales son deterministas por semilla y las instancias
son deterministas, asi que sus filas en los CSV siguen validas. Este script corre
SOLO los dos nuevos y los anexa a:

    results/baselines.csv         (168 proceso)
    results/baselines_bbob.csv    (216 BBOB, dims del instance space)
    results/henyg_baselines.csv   (3 controles HENYG)

Antes de anexar guarda copia *_5opt.csv de cada archivo. Si el script se corre
dos veces, detecta que SA/GA ya estan y se niega (no duplica filas).

Uso:  PYTHONHASHSEED=12345 ~/.venvs/la1/bin/python run_baselines_extend.py
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

from la1.portfolio import batch, bbob, column, flash, hen, reactor, sthe
from run_baselines import budget_for, N_SEEDS, run_ga, run_sa

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NEW = {"SA": run_sa, "GA": run_ga}
BBOB_DIMS = (4, 5, 6, 8, 10, 12, 20, 27, 75)


def extend(csv_path: Path, instances, with_domain: bool) -> None:
    df = pd.read_csv(csv_path)
    if set(NEW) & set(df.optimizer.unique()):
        print(f"  {csv_path.name}: SA/GA ya presentes, se omite")
        return
    backup = csv_path.with_name(csv_path.stem + "_5opt.csv")
    shutil.copy(csv_path, backup)

    prev = set(df.instance.unique())
    names = [i.name for i in instances]
    assert set(names) == prev, (
        f"{csv_path.name}: las instancias no coinciden con las del CSV "
        f"({len(names)} vs {len(prev)})")

    rows = []
    t_start = time.time()
    for k, inst in enumerate(instances, 1):
        b = budget_for(inst.d)
        t0 = time.time()
        for oname, fn in NEW.items():
            for seed in range(N_SEEDS):
                best = fn(inst, b, seed)
                row = {"instance": inst.name, "d": inst.d, "budget": b,
                       "optimizer": oname, "seed": seed, "best": best}
                if with_domain:
                    row["domain"] = inst.domain
                rows.append(row)
        print(f"  [{k:3d}/{len(instances)}] {inst.name:22s} d={inst.d:3d} "
              f"{time.time()-t0:6.1f}s  (total {(time.time()-t_start)/60:.1f} min)",
              flush=True)

    out = pd.concat([df, pd.DataFrame(rows)[df.columns]], ignore_index=True)
    out.to_csv(csv_path, index=False)
    print(f"  {csv_path.name}: {len(df)} -> {len(out)} filas "
          f"(respaldo en {backup.name})", flush=True)


def main() -> None:
    print("=== proceso (168) ===", flush=True)
    instances = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        instances += mod.load_all()
        keep, _ = mod.load_variants(8)
        instances += keep
    extend(RESULTS / "baselines.csv", instances, with_domain=True)

    print("\n=== BBOB (216) ===", flush=True)
    extend(RESULTS / "baselines_bbob.csv", bbob.load_all(BBOB_DIMS),
           with_domain=True)

    print("\n=== HENYG (3 controles) ===", flush=True)
    extend(RESULTS / "henyg_baselines.csv", hen.load_all_yg(), with_domain=False)

    print("\nLote final terminado.")


if __name__ == "__main__":
    main()
