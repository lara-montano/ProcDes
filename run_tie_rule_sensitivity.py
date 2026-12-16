"""Sensibilidad de tau a la regla de empates (cifra de main.tex, regla idxmin).

run_a13_stats.py reparte una victoria empatada entre los k metodos empatados
(credito 1/k, tolerancia 1e-9*max(1,|min|)). La regla alternativa da la
victoria completa al primer metodo empatado en el orden de OPTS (pandas
idxmin). Este script recalcula tau con esa regla sobre los CSV guardados para
reportar cuanto depende tau de la regla de empates.

Uso:  ~/.venvs/la1/bin/python run_tie_rule_sensitivity.py [--root DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]


def shares_idxmin(med: pd.DataFrame) -> np.ndarray:
    win = med.idxmin(axis=1)
    return np.array([(win == o).mean() for o in OPTS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()
    v3 = a.root / "results" / "v3"
    pr = pd.read_csv(v3 / "baselines_process_30seeds.csv")
    pr = pr[~pr.instance.str.startswith("HENYG")]
    bb = pd.read_csv(v3 / "baselines_bbob5_30seeds.csv")
    med_p = pr.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    med_b = bb.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    sp, sb = shares_idxmin(med_p), shares_idxmin(med_b)
    mask = np.array([o != "random" for o in OPTS])
    out = {"script": "run_tie_rule_sensitivity.py",
           "rule": "idxmin: victoria completa al primer metodo empatado en el orden de OPTS",
           "opts_order": OPTS,
           "tau_with_random": float(sps.kendalltau(sp, sb).statistic),
           "tau_no_random": float(sps.kendalltau(sp[mask], sb[mask]).statistic),
           "proc_share": dict(zip(OPTS, sp.round(4))),
           "bbob_share": dict(zip(OPTS, sb.round(4)))}
    if a.root.resolve() == Path(__file__).resolve().parent:
        (v3 / "tie_rule_sensitivity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
