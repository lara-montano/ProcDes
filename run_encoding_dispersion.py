"""Cuanto separa el paisaje una decision de MODELADO, comparada con cambiar de caso.

Las tres perillas que hemos medido hasta ahora mueven la instancia sin tocar la
fisica del problema:

    lambda      el peso de la penalizacion            (run_lambda_sweep.py)
    variantes   perturbacion de los parametros        (run_dispersion_all.py)
    codificacion  <-- esta, la que faltaba

Una "codificacion" aqui es un par de instancias con el MISMO caso fisico, la MISMA
dimension y los MISMOS limites, que solo difieren en una decision de modelado que
un ingeniero toma sin pensarla mucho:

    HEN      cargas secuenciales   vs  superestructura Yee-Grossmann con reparacion
    BATCH    retencion de orden 0  vs  retencion de primer orden (perfil lineal)
    REACTOR  estado unico y estable  vs  estado estable de menor temperatura

FLASH quedo fuera a proposito: al derivar sus limites desde el rango de validez de
Antoine, el dominio de busqueda cayo entero dentro de ese rango y las dos politicas
de validez se volvieron identicas. Un par que no separa nada no es un par.

La metrica es la misma que en run_dispersion_all.py, para que los tres numeros sean
comparables en la misma vara:

    d_enc   distancia mediana entre las dos codificaciones del mismo caso
    d_case  distancia mediana entre casos distintos
    ratio   d_enc / d_case

Uso:  ~/.venvs/la1/bin/python run_encoding_dispersion.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features
from la1.instance import normalize
from la1.portfolio import batch, hen, reactor
from la1.sampling import budgets_for, sobol_design

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_REPS = 3

# familia -> (cargador codificacion A, cargador codificacion B, etiquetas)
PAIRS = {
    "HEN": (hen.load_all, hen.load_all_yg,
            ("cargas secuenciales", "Yee-Grossmann con reparacion")),
    "BATCH": (batch.load_all, batch.load_all_linear,
              ("retencion de orden cero", "retencion de primer orden")),
    "REACTOR": (reactor.load_all, reactor.load_all_control, reactor.CONTROL_LABELS),
}


def features_of(inst, n_reps: int = N_REPS) -> list[dict]:
    n = budgets_for(inst.d)[-1]
    rows = []
    for rep in range(n_reps):
        X = sobol_design(inst.bounds, n, seed=1000 * rep + 7)
        res = inst.evaluate(X)
        v = res.viable
        if v.sum() < 20:
            continue
        f = cheap_features(normalize(X[v], inst.bounds), res.y[v])
        f.pop("_failed_blocks", None)
        f.pop("_skipped_blocks", None)
        rows.append({"instance": inst.name, "rep": rep, **f})
    return rows


def main() -> None:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    out = {}
    all_rows = []

    for fam, (load_a, load_b, labels) in PAIRS.items():
        A_inst, B_inst = load_a(), load_b()
        if len(A_inst) != len(B_inst):
            raise ValueError(f"{fam}: los cargadores no dan el mismo numero de casos")
        print(f"\n=== {fam} ===")
        print(f"  A = {labels[0]}")
        print(f"  B = {labels[1]}")

        rows = []
        # el par se identifica por posicion, no por nombre: los nombres difieren
        # justamente porque son codificaciones distintas
        tag = {}
        for k, (ia, ib) in enumerate(zip(A_inst, B_inst)):
            if ia.d != ib.d:
                raise ValueError(f"{fam}: dimensiones distintas en el par {k}")
            tag[ia.name] = (k, "A")
            tag[ib.name] = (k, "B")
            rows += features_of(ia)
            rows += features_of(ib)

        df = pd.DataFrame(rows)
        all_rows += [dict(family=fam, encoding=tag[r["instance"]][1],
                          case=tag[r["instance"]][0], **r)
                     for r in rows]

        M = df.groupby("instance")[usable].mean()
        Z = ((M - M.mean()) / M.std().replace(0.0, np.nan)).dropna(axis=1)
        names = list(Z.index)
        V = Z.to_numpy(float)
        D = np.linalg.norm(V[:, None] - V[None, :], axis=2)
        case_of = np.array([tag[n][0] for n in names])
        enc_of = np.array([tag[n][1] for n in names])

        # d_enc: A vs B del mismo caso
        within = [D[i, j] for i in range(len(names)) for j in range(len(names))
                  if i < j and case_of[i] == case_of[j] and enc_of[i] != enc_of[j]]
        # d_case: casos distintos (cualquier codificacion)
        between = [D[i, j] for i in range(len(names)) for j in range(len(names))
                   if i < j and case_of[i] != case_of[j]]
        d_enc = float(np.median(within)) if within else float("nan")
        d_case = float(np.median(between)) if between else float("nan")
        ratio = d_enc / d_case if d_case else float("nan")

        print(f"  features con varianza: {Z.shape[1]}/{len(usable)}")
        for k in sorted(set(case_of)):
            ii = [i for i in range(len(names)) if case_of[i] == k]
            a = [i for i in ii if enc_of[i] == "A"][0]
            b = [i for i in ii if enc_of[i] == "B"][0]
            print(f"    caso {k}: {names[a]:14s} <-> {names[b]:16s}  d={D[a, b]:6.3f}")
        print(f"  d_enc={d_enc:.3f}  d_case={d_case:.3f}  ratio={ratio:.3f}")

        out[fam] = {"labels": list(labels), "n_cases": len(A_inst),
                    "n_features_var": int(Z.shape[1]),
                    "d_enc": d_enc, "d_case": d_case, "ratio": ratio}

    pd.DataFrame(all_rows).to_csv(RESULTS / "encoding_dispersion_features.csv",
                                  index=False)
    (RESULTS / "encoding_dispersion.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")

    print("\n=== RESUMEN ===")
    print(f"{'familia':10s} {'d_enc':>8s} {'d_case':>8s} {'razon':>8s}")
    for fam, r in out.items():
        print(f"{fam:10s} {r['d_enc']:>8.3f} {r['d_case']:>8.3f} {r['ratio']:>8.3f}")


if __name__ == "__main__":
    main()
