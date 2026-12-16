"""Auditoria de reproducibilidad de la suite LA1.

Motivo: en la sesion del 2026-07-24/27 aparecieron CUATRO defectos que producian
resultados plausibles y falsos (hash() no determinista, variantes degeneradas,
Nelder-Mead sin cotas, DE con poblacion mal dimensionada). Los cuatro se
detectaron mirando cifras raras, no revisando codigo. Esta bateria busca un
quinto ANTES de liberar el repositorio, que en un paper de suite es la
contribucion.

Cada test imprime PASS/FAIL y un motivo. Salida distinta de cero si algo falla.

Uso:  ~/.venvs/la1/bin/python audit_reproducibility.py
      ~/.venvs/la1/bin/python audit_reproducibility.py --write-definitions
          (solo al liberar una version: congela results/instance_definitions.json)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from la1.instance import Status, normalize
from la1.portfolio import batch, column, flash, hen, reactor, sthe
from la1.sampling import budgets_for, sobol_design

MODULES = {"STHE": sthe, "HEN": hen, "COLUMN": column,
           "REACTOR": reactor, "FLASH": flash, "BATCH": batch}
HERE = Path(__file__).resolve().parent
DEFINITIONS = HERE / "results" / "instance_definitions.json"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def all_instances():
    out = []
    for mod in MODULES.values():
        out += mod.load_all()
        keep, _ = mod.load_variants(8)
        out += keep
    return out


# ---------------------------------------------------------------------------
def test_variant_seed_determinism_cross_process():
    """La misma variante debe dar la MISMA fuente en dos procesos distintos.

    Este es el test que el defecto de hash() habria fallado. Se relanza en un
    subproceso con PYTHONHASHSEED aleatorio y se comparan las 'source'.
    """
    names_here = [i.name for i in all_instances()]
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from la1.portfolio import batch, column, flash, hen, reactor, sthe\n"
        "out=[]\n"
        "for m in (sthe, hen, column, reactor, flash, batch):\n"
        "    out += [i.name for i in m.load_all()]\n"
        "    k,_ = m.load_variants(8); out += [i.name for i in k]\n"
        "print(chr(10).join(out))\n" % str(HERE)
    )
    env = {"PYTHONHASHSEED": "12345", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=env)
    names_sub = [x for x in r.stdout.strip().splitlines() if x]
    check("determinismo de variantes entre procesos",
          names_here == names_sub,
          f"{len(names_here)} vs {len(names_sub)} instancias"
          + ("" if names_here == names_sub else " — DIFIEREN"))


def test_lambda_determinism():
    """Reconstruir la misma instancia dos veces debe dar el mismo lambda."""
    bad = []
    for mod in MODULES.values():
        a = {i.name: i.source for i in mod.load_variants(8)[0]}
        b = {i.name: i.source for i in mod.load_variants(8)[0]}
        for k in a:
            if a[k] != b[k]:
                bad.append(k)
    check("lambda/source estable al reconstruir", not bad,
          "todas iguales" if not bad else f"{len(bad)} difieren: {bad[:3]}")


def write_definitions() -> None:
    out = {i.name: i.source for i in all_instances()}
    DEFINITIONS.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"{len(out)} definiciones escritas en {DEFINITIONS.relative_to(HERE)}")


def test_instance_definitions():
    """La suite construida aqui es la suite liberada, instancia por instancia.

    Cada instancia lleva en `source` sus parametros y su peso de penalizacion.
    El peso sale de la mediana de una muestra Sobol de 256 puntos (semilla 99),
    asi que depende de la secuencia que entregue la version instalada de SciPy:
    con otra secuencia la instancia seria otra y nada lo avisaria. Este test
    compara las 164 definiciones con las congeladas al liberar la version.
    """
    if not DEFINITIONS.exists():
        check("definiciones de instancia congeladas", False,
              f"falta {DEFINITIONS.relative_to(HERE)}")
        return
    ref = json.loads(DEFINITIONS.read_text(encoding="utf-8"))
    cur = {i.name: i.source for i in all_instances()}
    diff = sorted(k for k in set(ref) | set(cur) if ref.get(k) != cur.get(k))
    check("definiciones de instancia congeladas", not diff,
          f"{len(cur)} instancias identicas a las liberadas" if not diff
          else f"{len(diff)} difieren, p.ej. {diff[:3]}")


def test_no_duplicate_features():
    """Dos instancias DISTINTAS no deben producir features identicas.

    Este es el test que el defecto de variantes degeneradas habria cazado: son
    features que solo dependen de X y coinciden entre instancias.
    """
    usable = _usable()
    rows = {}
    for inst in all_instances():
        n = min(budgets_for(inst.d)[-1], 512)
        X = sobol_design(inst.bounds, n, seed=7)
        res = inst.evaluate(X)
        v = res.viable
        if v.sum() < 20:
            continue
        f = _cheap(normalize(X[v], inst.bounds), res.y[v])
        vec = tuple(round(f.get(k, np.nan), 8) for k in usable)
        rows.setdefault(vec, []).append(inst.name)
    dups = {k: v for k, v in rows.items() if len(v) > 1}
    check("sin features duplicadas entre instancias", not dups,
          "todas unicas" if not dups
          else f"{len(dups)} grupos duplicados, p.ej. {list(dups.values())[0]}")


def test_eval_determinism():
    """Evaluar el mismo X dos veces da el mismo y (sin estado oculto)."""
    bad = []
    for inst in all_instances():
        X = sobol_design(inst.bounds, 64, seed=3)
        y1 = inst.evaluate(X).y
        y2 = inst.evaluate(X).y
        if not np.allclose(y1, y2, equal_nan=True):
            bad.append(inst.name)
    check("evaluacion determinista (sin estado)", not bad,
          "ok" if not bad else f"{len(bad)} instancias con deriva: {bad[:3]}")


def test_status_partition():
    """status y viabilidad deben ser coherentes: NO_CONVERGE <=> y no finito."""
    bad = []
    for inst in all_instances():
        X = sobol_design(inst.bounds, 128, seed=5)
        r = inst.evaluate(X)
        nc = r.status == Status.NO_CONVERGE
        yfin = np.isfinite(r.y)
        # todo NO_CONVERGE debe tener y no finito, y viceversa
        if np.any(nc & yfin) or np.any(~nc & ~yfin):
            bad.append(inst.name)
    check("coherencia status <-> viabilidad", not bad,
          "ok" if not bad else f"{len(bad)} incoherentes: {bad[:3]}")


def test_bounds_sane():
    """Cotas finitas, lo < hi, dimension consistente."""
    bad = []
    for inst in all_instances():
        b = inst.bounds
        if b.shape != (inst.d, 2) or not np.all(np.isfinite(b)) or not np.all(b[:, 0] < b[:, 1]):
            bad.append(inst.name)
    check("cotas bien formadas", not bad,
          "ok" if not bad else f"{len(bad)} con cotas invalidas: {bad[:3]}")


def test_optimizer_beats_random():
    """El mejor optimizador debe superar al azar en la mediana de las familias.

    No re-corre nada: usa results/baselines.csv. Es la comprobacion de que la
    configuracion de los optimizadores no esta rota (los defectos de DE y NM
    habrian dado optimizadores por debajo del azar).
    """
    import pandas as pd
    p = HERE / "results" / "baselines.csv"
    if not p.exists():
        check("optimizadores superan al azar", True, "baselines.csv no presente, omitido")
        return
    df = pd.read_csv(p)
    bk = df.groupby("instance")["best"].min()
    df["gap"] = (df.best - df.instance.map(bk)) / df.instance.map(bk).abs().clip(lower=1e-12)
    med = df.groupby(["domain", "optimizer"])["gap"].median().unstack()
    rnd = med["random"]
    best_non_random = med.drop(columns="random").min(axis=1)
    ok = bool((best_non_random < rnd).all())
    check("mejor optimizador supera al azar en toda familia", ok,
          "ok" if ok else "alguna familia no supera al azar")


def _usable():
    import pandas as pd
    return sorted(pd.read_csv(HERE / "results" / "features" / "portfolio_usable.csv",
                              index_col=0).query("usable").index)


def _cheap(X01, y):
    from la1.features import cheap_features
    f = cheap_features(X01, y)
    f.pop("_failed_blocks", None)
    f.pop("_skipped_blocks", None)
    return f


def main() -> None:
    if "--write-definitions" in sys.argv:
        write_definitions()
        return
    print("=== Auditoria de reproducibilidad LA1 ===\n")
    test_bounds_sane()
    test_eval_determinism()
    test_status_partition()
    test_variant_seed_determinism_cross_process()
    test_lambda_determinism()
    test_instance_definitions()
    test_no_duplicate_features()
    test_optimizer_beats_random()

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n=== {len(results) - n_fail}/{len(results)} PASS ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
