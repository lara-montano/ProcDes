"""Completa results/v3/b2_analysis.json con las cifras que analyze() no escribe.

run_b2_constrained.py --analyze escribe las cuotas, las dos tau y la rama. El
manuscrito usa ademas:
  l1_shares_process_vs_bbob         distancia L1 entre perfiles de cuotas
  l1_shares_process_vs_constrained  (suma de |diferencia| sobre los 7 metodos)
  tau_ci95_bootstrap_by_function    IC 95 % de tau(proceso, BBOB restringida)
                                    remuestreando funciones restringidas
  reading                           lectura sustantiva (texto)
Antes estas claves se agregaban a mano (piloto_resultados.md §42.1-42.2).

El IC usa 10 000 remuestreos de funciones (default_rng(0)). Con siete
optimizadores tau toma valores discretos, y el intervalo guardado
[-0.067, 0.467] se reproduce igual con cualquier semilla probada.

Uso (despues de run_b2_constrained.py --analyze):
  ~/.venvs/la1/bin/python run_b2_extras.py            # escribe JSON y tabla del SI
  ~/.venvs/la1/bin/python run_b2_extras.py --root DIR # recalcula sobre DIR, solo imprime
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
B = 10_000


def extras(root: Path) -> dict:
    v3 = root / "results" / "v3"
    S = json.loads((v3 / "stats_v3.json").read_text())
    sp = np.array([S["a1"][o]["proc_frac"] for o in OPTS])
    sb = np.array([S["a1"][o]["bbob_frac"] for o in OPTS])
    df = pd.read_csv(v3 / "b2_constrained.csv")
    med = df.groupby(["instance", "optimizer"]).best.median().unstack()[OPTS]
    mn = med.min(axis=1)
    tol = 1e-9 * np.maximum(1.0, mn.abs())
    W = med.sub(mn, axis=0).le(tol, axis=0).astype(float)
    W = W.div(W.sum(axis=1), axis=0)
    sc = W.mean().reindex(OPTS).to_numpy()
    mask = np.array([o != "random" for o in OPTS])
    fid = W.index.str.extract(r"CONS_(f\d+)_", expand=False).to_numpy()
    funcs = np.unique(fid)
    groups = {f: np.where(fid == f)[0] for f in funcs}
    Wn = W.to_numpy()
    rng = np.random.default_rng(0)
    taus = []
    for _ in range(B):
        idx = np.concatenate([groups[f] for f in rng.choice(funcs, len(funcs))])
        taus.append(sps.kendalltau(sp[mask], Wn[idx].mean(0)[mask]).statistic)
    lo, hi = np.nanpercentile(taus, [2.5, 97.5])
    return {"l1_shares_process_vs_bbob": float(np.abs(sp - sb).sum()),
            "l1_shares_process_vs_constrained": float(np.abs(sp - sc).sum()),
            "tau_ci95_bootstrap_by_function": [round(float(lo), 3), round(float(hi), 3)],
            "_shares": {"process": dict(zip(OPTS, sp)), "bbob": dict(zip(OPTS, sb)),
                        "constrained": dict(zip(OPTS, sc))}}


def reading(b2: dict, ex: dict) -> str:
    sh = ex["_shares"]
    return (f"tau sube {b2['delta']:.3f} (rama {'(a)' if abs(b2['delta']) < 0.3 else '(b)'} "
            f"por {abs(0.3 - abs(b2['delta'])):.3f}, IC amplio), pero es un resumen grueso: "
            "en las cuotas, anadir restricciones aleja el perfil sintetico del de proceso "
            f"(L1 {100 * ex['l1_shares_process_vs_bbob']:.1f}->"
            f"{100 * ex['l1_shares_process_vs_constrained']:.1f} en puntos porcentuales). "
            f"CMA-ES pasa de {sh['bbob']['CMA-ES']:.1%} a {sh['constrained']['CMA-ES']:.1%} "
            f"(proceso: {sh['process']['CMA-ES']:.1%}) y PSO de {sh['bbob']['PSO']:.1%} a "
            f"{sh['constrained']['PSO']:.1%} (proceso: {sh['process']['PSO']:.1%}). Si el "
            "no-transfer fuera efecto de las restricciones, la suite restringida deberia "
            "parecerse MAS al dominio; se parece MENOS.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()
    p = a.root / "results" / "v3" / "b2_analysis.json"
    b2 = json.loads(p.read_text())
    ex = extras(a.root)
    for k in ("l1_shares_process_vs_bbob", "l1_shares_process_vs_constrained",
              "tau_ci95_bootstrap_by_function"):
        b2[k] = ex[k]
    b2["reading"] = reading(b2, ex)
    # --root apunta a un respaldo: solo recalcula e imprime, nunca escribe ahi
    write = a.root.resolve() == Path(__file__).resolve().parent
    if write:
        p.write_text(json.dumps(b2, indent=2))
    # Tabla del SI (antes se escribia a mano con el mismo formato)
    sh = ex["_shares"]
    rows = "\n".join(f"{o} & {sh['process'][o]:.3f} & {sh['bbob'][o]:.3f} & "
                     f"{sh['constrained'][o]:.3f} \\\\" for o in OPTS if o != "random")
    tex = ("% Generada por run_b2_extras.py desde results/v3/b2_analysis.json\n"
           "\\begin{tabular}{lrrr}\n\\toprule\n"
           "Optimizer & process & BBOB & BBOB-constrained \\\\\n\\midrule\n"
           f"{rows}\n\\bottomrule\n\\end{{tabular}}\n"
           f"% L1 al perfil de proceso: BBOB {b2['l1_shares_process_vs_bbob']:.3f},\n"
           f"% restringida {b2['l1_shares_process_vs_constrained']:.3f}; "
           f"tau {b2['tau_process_vs_constrained']:+.3f}\n")
    tdir = a.root / "manuscrito" / "SI" / "tables"
    if write and tdir.exists():
        (tdir / "b2_constrained.tex").write_text(tex, encoding="utf-8")
    print(json.dumps({k: b2[k] for k in ("tau_process_vs_constrained", "tau_process_vs_bbob",
                                          "delta", "branch", "l1_shares_process_vs_bbob",
                                          "l1_shares_process_vs_constrained",
                                          "tau_ci95_bootstrap_by_function", "reading")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
