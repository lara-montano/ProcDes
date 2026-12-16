"""Recalcula, sin evaluar instancias, los resumenes que dependen de las features.

Los scripts originales (run_lambda_sweep.py, run_instance_space.py,
run_henyg_check.py, run_dispersion_all.py) calculan las features y despues los
resumenes. Correrlos completos re-evaluaria HEN a d = 75 con hilos BLAS
distintos de los de julio, y las filas no STHE dejarian de ser bit a bit
iguales. Este script toma las features ya guardadas y repite SOLO la parte de
resumen, con el mismo codigo.

Resumenes:
  lambda_sweep_summary.json   run_lambda_sweep.py:99-127, con las 26 features
                              guardadas en lambda_sweep.csv (el conjunto previo
                              al filtro de invariancia de escala)
  lambda_sweep_extra.json     NUEVO: la misma razon con las 21 features
                              utilizables, la banda plausible 1-100 y el
                              desplazamiento medio por feature
  instance_space_projection.csv, instance_space_summary.json
                              run_instance_space.py:94-144
  henyg_check.json            solo nn, features_used, n_rugged y verdict
                              (run_henyg_check.py:78-118, 156-170); ganadores
                              y brechas no dependen de STHE y se conservan
  dispersion_all.json         run_dispersion_all.py, con las 21 features
                              utilizables actuales

`--replay DIR` corre todo sobre los archivos de DIR (un respaldo previo) y
compara con los resumenes guardados ahi, sin escribir.

Uso:
  ~/.venvs/la1/bin/python run_offline_recompute.py --replay <respaldo>
  ~/.venvs/la1/bin/python run_offline_recompute.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FACTORS = (0.1, 1.0, 10.0, 100.0, 1000.0)
REF_FACTOR = 10.0
N_REPS = 3
STHE_CASES = ("CASE1", "CASE2", "CASE3", "CASE4")
HEN_CASES = ("2H2C", "3H3C", "5H5C")
RUGGED = {"f16", "f21", "f23"}
PROC_DOMAINS = ["STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH"]
DISP_FAMILIES = ["STHE", "COLUMN", "REACTOR", "HEN", "BATCH"]
RATIO_CLUMPED = 0.25


def usable_list(res: Path) -> list[str]:
    return sorted(pd.read_csv(res / "features" / "portfolio_usable.csv",
                              index_col=0).query("usable").index)


# ---------------------------------------------------------------- lambda
def lambda_ratios(df: pd.DataFrame, feats: list[str], factors=FACTORS) -> dict:
    df = df[df["factor"].isin(factors)]
    ref = df[df["factor"] == REF_FACTOR][feats]
    mu, sd = ref.mean(), ref.std().replace(0.0, np.nan)
    Z = (df[feats] - mu) / sd
    Z = Z.loc[:, Z.notna().all()]
    Zdf = pd.concat([df[["instance", "factor"]], Z], axis=1)
    cols = list(Z.columns)
    cent = Zdf.groupby(["instance", "factor"])[cols].mean()
    ref_cent = cent.xs(REF_FACTOR, level="factor")
    inter = [np.linalg.norm(ref_cent.iloc[i] - ref_cent.iloc[j])
             for i in range(len(ref_cent)) for j in range(i + 1, len(ref_cent))]
    d_inter = float(np.median(inter))
    out = []
    for name in list(STHE_CASES) + list(HEN_CASES):
        c = cent.loc[name]
        ref_row = c.loc[REF_FACTOR]
        d_intra = float(max(np.linalg.norm(c.loc[f] - ref_row) for f in factors))
        out.append({"instance": name, "d_intra": d_intra, "d_inter": d_inter,
                    "ratio": d_intra / d_inter})
    # desplazamiento medio |dz| por feature, sobre instancias y factores != ref
    dz = {}
    for f in cols:
        vals = []
        for name in list(STHE_CASES) + list(HEN_CASES):
            c = cent.loc[name]
            vals += [abs(c.loc[fa, f] - c.loc[REF_FACTOR, f])
                     for fa in factors if fa != REF_FACTOR]
        dz[f] = float(np.mean(vals))
    return {"d_inter": d_inter, "per_instance": out, "features_used": cols,
            "mean_abs_dz_by_feature": dict(sorted(dz.items(), key=lambda kv: -kv[1]))}


def lambda_summary(res: Path) -> tuple[str, str]:
    df = pd.read_csv(res / "lambda_sweep.csv", float_precision="round_trip")
    stored = list(df.columns[3:])
    r = lambda_ratios(df, stored)
    summary = json.dumps(
        {"factors": list(FACTORS), "ref_factor": REF_FACTOR, "n_reps": N_REPS,
         "d_inter": r["d_inter"], "per_instance": r["per_instance"],
         "features_used": r["features_used"]}, indent=2)
    usable = usable_list(res)
    inv = lambda_ratios(df, [c for c in usable if c in df.columns])
    band = lambda_ratios(df, [c for c in usable if c in df.columns],
                         factors=(1.0, 10.0, 100.0))
    extra = json.dumps({
        "script": "run_offline_recompute.py",
        "note": ("ratio d_intra/d_inter del barrido de lambda. 'all26' usa las 26 "
                 "features guardadas en lambda_sweep.csv (previas al filtro de "
                 "invariancia de escala, como lambda_sweep_summary.json); "
                 "'usable21' usa las features utilizables; 'usable21_band_1_100' "
                 "restringe los factores a la banda plausible 1-100."),
        "all26_mean_abs_dz_by_feature": r["mean_abs_dz_by_feature"],
        "usable21": {k: inv[k] for k in ("d_inter", "per_instance", "features_used")},
        "usable21_band_1_100": {k: band[k] for k in ("d_inter", "per_instance")},
    }, indent=2)
    return summary, extra


# ---------------------------------------------------------- instance space
def instance_space(res: Path) -> tuple[str, str]:
    usable = usable_list(res)
    df = pd.read_csv(res / "instance_space_features.csv", float_precision="round_trip")
    M = df.groupby(["instance", "domain", "d"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    X, cols = X[:, keep], [c for c, k in zip(usable, keep) if k]
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    PC = U[:, :2] * S[:2]
    var = (S ** 2 / (S ** 2).sum())[:2]
    M["PC1"], M["PC2"] = PC[:, 0], PC[:, 1]
    buf = io.StringIO()
    M[["instance", "domain", "d", "PC1", "PC2"]].to_csv(buf, index=False)
    proc = Z[M["domain"].isin(PROC_DOMAINS).to_numpy()]
    synth = Z[(M["domain"] == "BBOB").to_numpy()]

    def med_pairwise(A, B):
        return float(np.median([np.linalg.norm(a - b) for a in A for b in B]))

    within_p = med_pairwise(proc, proc)
    within_s = med_pairwise(synth, synth)
    between = med_pairwise(proc, synth)
    nn_same = 0
    for i, z in enumerate(proc):
        dp = min(np.linalg.norm(z - o) for j, o in enumerate(proc) if j != i)
        ds = min(np.linalg.norm(z - o) for o in synth)
        nn_same += dp < ds
    summary = json.dumps({
        "n_process": int(len(proc)), "n_bbob": int(len(synth)),
        "features": cols, "explained_var_pc1_pc2": [float(v) for v in var],
        "median_within_process": within_p, "median_within_bbob": within_s,
        "median_between": between, "ratio_between_within": between / within_p,
        "frac_process_nn_is_process": nn_same / len(proc),
    }, indent=2)
    return buf.getvalue(), summary


# ------------------------------------------------------------------ HENYG
def henyg(res: Path) -> str:
    usable = usable_list(res)
    # El original tenia las features HENYG en memoria (exactas) y leia la
    # referencia con el parser por defecto; esta combinacion lo reproduce bit a bit.
    fdf = pd.read_csv(res / "henyg_features.csv", float_precision="round_trip")
    ref = pd.read_csv(res / "instance_space_features.csv")
    M = ref.groupby(["instance", "domain"])[usable].mean().reset_index()
    X = M[usable].to_numpy(float)
    keep = np.isfinite(X).all(axis=0)
    cols = [c for c, k in zip(usable, keep) if k]
    isb = M.domain.eq("BBOB").to_numpy()
    names = M.instance.to_numpy()
    H = fdf.groupby("instance")[usable].mean()
    missing = [c for c in cols if not np.isfinite(H[c]).all()]
    cols_eff = [c for c in cols if c not in missing] if missing else cols
    Zr = ((M[cols_eff] - M[cols_eff].mean()) / M[cols_eff].std()).to_numpy(float)
    Hz = ((H[cols_eff] - M[cols_eff].mean()) / M[cols_eff].std()).to_numpy(float)
    nn_rows = []
    for i, name in enumerate(H.index):
        d_all = np.linalg.norm(Zr - Hz[i], axis=1)
        j_bb = np.where(isb)[0][np.argmin(d_all[isb])]
        j_any = int(np.argmin(d_all))
        fn = re.search(r"(f\d+)", names[j_bb]).group(1)
        nn_rows.append({"instance": name, "nn_bbob": names[j_bb], "fn": fn,
                        "rugged": fn in RUGGED, "d_bbob": float(d_all[j_bb]),
                        "nn_any": names[j_any], "d_any": float(d_all[j_any])})
    out = json.loads((res / "henyg_check.json").read_text(encoding="utf-8"))
    out["features_used"] = len(cols_eff)
    out["nn"] = nn_rows
    n_rug = sum(r["rugged"] for r in nn_rows)
    n_pso = out["n_pso_wins"]
    if n_rug == 3 and n_pso == 3:
        v = ("La codificacion B conserva la region rugosa y el ganador: "
             "la rugosidad es fisica, no artefacto de la codificacion A.")
    elif n_rug == 0:
        v = ("La codificacion B SALE de la region rugosa: la rugosidad "
             "la ponia la codificacion. Cambia la lectura de §4.3.")
    else:
        v = "Resultado mixto: reportar caso por caso."
    out["n_rugged"] = n_rug
    out["verdict"] = v
    return json.dumps(out, indent=2)


# ------------------------------------------------------- dispersion (all)
def dispersion_all(res: Path) -> tuple[str, dict]:
    usable = usable_list(res)
    feats = pd.read_csv(res / "dispersion_all_features.csv", float_precision="round_trip")
    out, per_case = {}, {}
    for fam in DISP_FAMILIES:
        df = feats[feats.family == fam]
        M = df.groupby("instance")[usable].mean()
        Z = ((M - M.mean()) / M.std().replace(0.0, np.nan)).dropna(axis=1)
        names = list(Z.index)
        A = Z.to_numpy(float)
        D = np.linalg.norm(A[:, None] - A[None, :], axis=2)
        groups = [n.split("_v")[0] for n in names]
        gset = sorted(set(groups))
        idx = {g: [i for i, gg in enumerate(groups) if gg == g] for g in gset}
        within = [D[i, j] for g in gset for i in idx[g] for j in idx[g] if i < j]
        between = [D[i, j] for a in gset for b in gset if a < b
                   for i in idx[a] for j in idx[b]]
        d_var = float(np.median(within)) if within else float("nan")
        d_case = float(np.median(between)) if between else float("nan")
        ratio = d_var / d_case if d_case else float("nan")
        per_case[fam] = {g: float(np.median([D[i, j] for i in idx[g] for j in idx[g]
                                             if i < j])) for g in gset}
        # Conteos desde los datos (8 variantes candidatas por caso base); antes se
        # copiaban del JSON guardado y quedaban viejos si cambiaba la suite.
        variants = [n for n in names if "_v" in n]
        cand = [f"{g}_v{k:02d}" for g in gset for k in range(8)]
        dropped = sorted(set(cand) - set(variants))
        out[fam] = {"n_base": len(gset), "n_variants": len(variants),
                    "n_dropped": len(dropped), "dropped": dropped,
                    "frac_dropped": len(dropped) / len(cand),
                    "n_features_var": int(Z.shape[1]),
                    "d_var": d_var, "d_case": d_case, "ratio": ratio,
                    "verdict": "APELMAZADAS" if ratio < RATIO_CLUMPED else "DISPERSAS"}
    return json.dumps(out, indent=2), per_case


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, default=None)
    args = ap.parse_args()
    base = args.replay if args.replay else HERE
    res = base / "results"

    lam, lam_extra = lambda_summary(res)
    proj, is_sum = instance_space(res)
    hy = henyg(res)
    disp, per_case = dispersion_all(res)

    targets = {
        "results/lambda_sweep_summary.json": lam,
        "results/instance_space_projection.csv": proj,
        "results/instance_space_summary.json": is_sum,
        "results/henyg_check.json": hy,
        "results/dispersion_all.json": disp,
    }
    if args.replay:
        for rel, txt in targets.items():
            same = (base / rel).read_text(encoding="utf-8") == txt
            print(f"{'SAME' if same else 'DIFF'}  {rel}")
        d = json.loads(disp)
        print("dispersion_all con las features utilizables actuales:",
              {f: round(v["ratio"], 4) for f, v in d.items()})
        print("nn HENYG:", [r["fn"] for r in json.loads(hy)["nn"]])
        return
    for rel, txt in targets.items():
        (HERE / rel).write_text(txt, encoding="utf-8")
    (HERE / "results" / "lambda_sweep_extra.json").write_text(lam_extra, encoding="utf-8")
    (HERE / "results" / "dispersion_all_per_case.json").write_text(
        json.dumps(per_case, indent=2), encoding="utf-8")
    print("escritos:", list(targets) + ["results/lambda_sweep_extra.json",
                                         "results/dispersion_all_per_case.json"])


if __name__ == "__main__":
    main()
