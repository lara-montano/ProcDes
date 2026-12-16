"""B3 — Gate del mapeo familia -> funcion con el vecindario sintetico expandido.

Compuerta pre-declarada (plan_v3 §B3, firmada antes de correr nada):

    El mapeo familia -> funcion se sostiene si la concentracion top-2 por
    familia no cae mas de 15 puntos respecto de la tabla congelada. Si cae
    mas en alguna familia -> el mapeo era artefacto de la instancia unica
    i1 y la seccion R3 del manuscrito se reescribe como inestable. El
    titular (A/B) no depende de este gate.

Metodologia: EXACTAMENTE la de `recompute_stats7.py` §4 (mismo conjunto de
features utilizables, media sobre replicas, columnas finitas en todas las
instancias, z-score, vecino BBOB mas cercano euclidiano, funcion extraida del
nombre). Lo unico que cambia entre modos es el conjunto sintetico:

  --frozen : BBOB congelado (216 = 24 func x 9 dims, solo i1). REFERENCE guarda
             los valores de la suite y sirve como regresion.
  (default): BBOB expandido (1080 = 24 x 9 x i1-i5, results/v3/features_bbob5.csv).

Reporta ademas: identidad de las funciones top-2 (¿HEN sigue en f16/f23?),
el conjunto rugoso (vecino en f16/f21/f23, del que depende §4.3) y el
descriptivo d_inst/d_func (analogo sintetico de d_var/d_case; se reporta
citando a Long et al. 2022, NO como novedad — enmienda del radar S0).

Uso:  ~/.venvs/la1/bin/python run_b3_gate.py [--frozen]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
V3 = RESULTS / "v3"
FAMILIES = ("STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH")
RUGGED = {"f16", "f21", "f23"}
GATE_DROP = 0.15
# Regresion del modo --frozen: concentraciones top-2 de la suite de 164 instancias.
REFERENCE = {"FLASH": 1.000, "HEN": 0.926, "COLUMN": 0.800, "STHE": 0.806,
             "REACTOR": 0.741, "BATCH": 0.778}


def load_matrix(bbob_source: str) -> pd.DataFrame:
    usable = sorted(pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                                index_col=0).query("usable").index)
    fe = pd.read_csv(RESULTS / "instance_space_features.csv")
    proc = fe[fe.domain != "BBOB"]
    if bbob_source == "frozen":
        bbob = fe[fe.domain == "BBOB"]
    else:
        bbob = pd.read_csv(V3 / "features_bbob5.csv")
        assert bbob.domain.eq("BBOB").all()
    both = pd.concat([proc, bbob], ignore_index=True)
    M = both.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    return M, usable


def nn_functions(M: pd.DataFrame, usable: list[str]) -> tuple[dict, int, np.ndarray]:
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    X = X[:, keep]
    Z = (X - X.mean(0)) / X.std(0)
    isb = M.domain.eq("BBOB").to_numpy()
    names = M.instance.to_numpy()
    bidx = np.where(isb)[0]
    Zb = Z[bidx]
    nn = {}
    for i in np.where(~isb)[0]:
        j = bidx[int(np.argmin(np.linalg.norm(Z[i] - Zb, axis=1)))]
        nn[names[i]] = re.search(r"(f\d+)", names[j]).group(1)
    return nn, int(keep.sum()), Z[isb], M[isb.tolist()] if False else M[M.domain.eq("BBOB")]


def concentration(nn: dict, M: pd.DataFrame) -> dict:
    fam_of = dict(zip(M.instance, M.domain))
    res = {}
    for fam in FAMILIES:
        funcs = pd.Series([f for n, f in nn.items() if fam_of[n] == fam])
        top2 = funcs.value_counts().head(2)
        res[fam] = {"n": int(len(funcs)),
                    "top2_funcs": list(top2.index),
                    "top2_conc": float(top2.sum() / len(funcs)),
                    "top1_conc": float(top2.iloc[0] / len(funcs))}
    return res


def d_inst_over_d_func(Zb: np.ndarray, Mb: pd.DataFrame) -> dict:
    """Descriptivo B3: dispersion entre instancias de una misma funcion vs
    entre funciones distintas, a dimension fija (se cita Long et al. 2022)."""
    fid = Mb.instance.str.extract(r"(f\d+)")[0].to_numpy()
    dd = Mb.d.to_numpy()
    per_d = {}
    for d in sorted(set(dd)):
        idx = np.where(dd == d)[0]
        within, between = [], []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                dist = float(np.linalg.norm(Zb[i] - Zb[j]))
                (within if fid[i] == fid[j] else between).append(dist)
        if within and between:
            per_d[int(d)] = float(np.median(within) / np.median(between))
    return {"per_d": per_d, "median": float(np.median(list(per_d.values())))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", action="store_true")
    args = ap.parse_args()
    mode = "frozen" if args.frozen else "expanded"

    M, usable = load_matrix(mode)
    n_bbob = int(M.domain.eq("BBOB").sum())
    nn, ncols, Zb, Mb = nn_functions(M, usable)
    conc = concentration(nn, M)
    rugged = sorted(n for n, f in nn.items() if f in RUGGED)

    print(f"modo={mode}  BBOB={n_bbob}  features finitas={ncols}/{len(usable)}")
    print(f"{'familia':8s} {'n':>3s}  {'top-2':22s} {'conc':>6s}"
          + ("  ref  gate" if mode == "expanded" else "  ref"))
    ref_top2 = {}
    if mode == "expanded" and (V3 / "b3_gate_frozen.json").exists():
        fro = json.loads((V3 / "b3_gate_frozen.json").read_text())
        ref_top2 = {f: v["top2_conc"] for f, v in fro["concentration"].items()}
    verdicts = {}
    for fam in FAMILIES:
        c = conc[fam]
        line = (f"{fam:8s} {c['n']:3d}  {','.join(c['top2_funcs']):22s} "
                f"{c['top2_conc']:6.0%}")
        if mode == "frozen":
            line += f"  {REFERENCE[fam]:.0%}"
        elif ref_top2:
            drop = ref_top2[fam] - c["top2_conc"]
            verdicts[fam] = drop <= GATE_DROP
            line += (f"  {ref_top2[fam]:.0%}  "
                     f"{'PASS' if verdicts[fam] else 'FAIL'} (drop {drop:+.0%})")
        print(line)

    out = {"mode": mode, "n_bbob": n_bbob, "n_finite_features": ncols,
           "concentration": conc, "rugged_set": rugged,
           "n_rugged": len(rugged)}
    if mode == "frozen":
        ok = all(abs(conc[f]["top2_conc"] - REFERENCE[f]) < 0.005
                 or abs(conc[f]["top1_conc"] - REFERENCE[f]) < 0.005
                 for f in FAMILIES)
        out["regression_vs_reference"] = ok
        print(f"\nREGRESION vs referencia de la suite: {'PASS' if ok else 'FAIL'}")
        (V3 / "b3_gate_frozen.json").write_text(json.dumps(out, indent=2))
    else:
        out["d_inst_over_d_func"] = d_inst_over_d_func(Zb, Mb)
        out["gate_drop_threshold"] = GATE_DROP
        out["gate_pass_by_family"] = verdicts
        out["gate_verdict"] = ("PASS" if all(verdicts.values())
                               else "FAIL: " + ",".join(f for f, v in verdicts.items() if not v))
        print(f"\nrugosas: {len(rugged)} instancias")
        print(f"d_inst/d_func mediana: {out['d_inst_over_d_func']['median']:.3f}")
        print(f"\nGATE B3: {out['gate_verdict']}")
        (V3 / "b3_gate.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
