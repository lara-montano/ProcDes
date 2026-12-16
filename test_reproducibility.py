"""Auditoria de reproducibilidad de la suite LA1.

POR QUE EXISTE ESTE ARCHIVO
---------------------------
Durante la construccion de la suite (2026-07-24 a 27) aparecieron cuatro defectos
que producian resultados plausibles y falsos: hash() no determinista en las
semillas de variantes, variantes degeneradas con features identicas, Nelder-Mead
buscando fuera de cotas, y DE reducido a una generacion por mal dimensionamiento
de poblacion. LOS CUATRO se detectaron mirando cifras anomalas, NINGUNO revisando
codigo. Este archivo convierte cada uno de esos modos de fallo en un test, mas
los controles generales que una suite publica debe pasar.

Uso:  ~/.venvs/la1/bin/python test_reproducibility.py          # todo
      ~/.venvs/la1/bin/python test_reproducibility.py quick    # sin los lentos
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "ok " if ok else "FALLA"
    print(f"  [{mark}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def all_instances():
    from la1.portfolio import batch, column, flash, hen, reactor, sthe

    out = []
    for mod in (sthe, hen, column, reactor, flash, batch):
        out += mod.load_all()
        keep, _ = mod.load_variants(8)
        out += keep
    return out


# =============================================================================
# T1. Determinismo ENTRE PROCESOS (el modo de fallo del hash aleatorizado)
# =============================================================================
# La unica prueba valida es comparar dos procesos Python independientes: dentro
# de un mismo proceso, hash() es estable y el defecto original no se ve.
_CHILD_SNIPPET = r"""
import numpy as np, json, sys
sys.path.insert(0, {here!r})
from la1.portfolio import batch, column, flash, hen, reactor, sthe
from la1.sampling import sobol_design
sig = {{}}
for mod in (sthe, hen, column, reactor, flash, batch):
    for inst in mod.load_all() + mod.load_variants(8)[0]:
        X = sobol_design(inst.bounds, 64, seed=11)
        r = inst.evaluate(X)
        y = np.where(np.isfinite(r.y), r.y, -1.0)
        sig[inst.name] = [float(np.round(y.sum(), 6)), int(r.status.sum()),
                          inst.source]
print(json.dumps(sig, sort_keys=True))
"""


def t1_cross_process_determinism() -> None:
    print("\nT1. Determinismo entre procesos (2 procesos independientes, 64 evals/instancia)")
    snippet = _CHILD_SNIPPET.format(here=str(HERE))
    outs = []
    for k in range(2):
        t0 = time.time()
        r = subprocess.run([PY, "-W", "ignore", "-c", snippet],
                           capture_output=True, text=True, timeout=1800)
        check(f"proceso {k+1} termina sin error", r.returncode == 0,
              (r.stderr.strip()[-200:] if r.returncode else f"{time.time()-t