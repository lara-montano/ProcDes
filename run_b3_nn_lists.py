"""Distribucion completa de funciones BBOB vecinas por familia (B3).

run_b3_gate.py solo guarda las dos funciones mas frecuentes por familia. El
manuscrito cita la lista completa (por ejemplo, todas las funciones vecinas de
STHE y REACTOR con el BBOB expandido); este script la calcula con las mismas
funciones de run_b3_gate.py, en los dos modos.

Uso:  ~/.venvs/la1/bin/python run_b3_nn_lists.py [--root DIR]
      --root permite correrlo sobre un respaldo para comparar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import run_b3_gate as b3


def lists(mode: str) -> dict:
    M, usable = b3.load_matrix(mode)
    nn, ncols, _, _ = b3.nn_functions(M, usable)
    fam_of = dict(zip(M.instance, M.domain))
    out = {}
    for fam in b3.FAMILIES:
        counts = pd.Series([f for n, f in nn.items() if fam_of[n] == fam]).value_counts()
        out[fam] = {f: int(c) for f, c in counts.items()}
    return {"n_finite_features": ncols, "counts_by_family": out}


# Lectura adicional que reporta el SI: la compuerta del mapeo sin estas dos
# features de dispersion.
EARLIER_UNDEFINED = ("disp.ratio_mean_02", "disp.ratio_median_02")


def gate_without(dropped: tuple[str, ...]) -> dict:
    """Lectura adicional: la compuerta del mapeo sin las features indicadas."""
    out = {}
    for mode in ("frozen", "expanded"):
        M, usable = b3.load_matrix(mode)
        nn, ncols, _, _ = b3.nn_functions(M, [u for u in usable if u not in dropped])
        c = b3.concentration(nn, M)
        out[mode] = {"n_finite_features": ncols,
                     "top2": {f: {"funcs": c[f]["top2_funcs"], "conc": c[f]["top2_conc"]}
                              for f in b3.FAMILIES}}
    drop = {f: out["frozen"]["top2"][f]["conc"] - out["expanded"]["top2"][f]["conc"]
            for f in b3.FAMILIES}
    out["drop"] = drop
    out["gate_pass_by_family"] = {f: bool(d <= b3.GATE_DROP) for f, d in drop.items()}
    return out


def by_base_case(mode: str, prefix: str) -> dict:
    """Funcion vecina por caso base (la instancia base y el conteo de su grupo)."""
    M, usable = b3.load_matrix(mode)
    nn, _, _, _ = b3.nn_functions(M, usable)
    out = {}
    for name, f in nn.items():
        if name.startswith(prefix):
            g = out.setdefault(name.split("_v")[0], {"base_instance": None, "counts": {}})
            g["counts"][f] = g["counts"].get(f, 0) + 1
            if "_v" not in name:
                g["base_instance"] = f
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    a = ap.parse_args()
    if a.root:
        b3.RESULTS = a.root / "results"
        b3.V3 = b3.RESULTS / "v3"
    res = {"script": "run_b3_nn_lists.py",
           "frozen_i1": lists("frozen"), "expanded_i1_i5": lists("expanded"),
           "batch_by_base_case": {"frozen_i1": by_base_case("frozen", "BATCH_"),
                                  "expanded_i1_i5": by_base_case("expanded", "BATCH_")},
           "additional_without_earlier_undefined_features": {
               "features_dropped": list(EARLIER_UNDEFINED),
               **gate_without(EARLIER_UNDEFINED)}}
    txt = json.dumps(res, indent=2)
    if a.root:
        print(txt)
        return
    (b3.V3 / "b3_nn_lists.json").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
