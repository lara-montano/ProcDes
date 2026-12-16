"""Protocolo de estabilidad sobre el portafolio vivo (replicas Sobol independientes).

A diferencia del piloto de DA1, aqui cada replica es un diseno Sobol completo y
distinto: es el protocolo correcto, sin la subestimacion de variabilidad que
introduce submuestrear un pool fijo.

Uso:  ~/.venvs/la1/bin/python run_portfolio.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from la1.features import cheap_features, domain_descriptors
from la1.instance import normalize
from la1.portfolio.batch import load_all as load_batch_all
from la1.portfolio.column import load_all as load_col_all
from la1.portfolio.flash import load_all as load_flash_all
from la1.portfolio.hen import load_all as load_hen_all
from la1.portfolio.reactor import load_all as load_cstr_all
from la1.portfolio.sthe import load_all as load_sthe_all
from la1.sampling import N_REPS, budgets_for, sobol_design
from la1.stability import CV_THRESHOLD, dispersion_table, gate, usable_features

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"


def run_instance(inst, budgets=None, n_reps=N_REPS) -> tuple[list[dict], list[dict]]:
    rows, dom_rows = [], []
    budgets = budgets or budgets_for(inst.d)
    for budget in budgets:
        for rep in range(n_reps):
            X = sobol_design(inst.bounds, budget, seed=1000 * rep + 7)
            res = inst.evaluate(X)
            dom = domain_descriptors(res)
            dom_rows.append({"instance": inst.name, "budget": budget, "rep": rep, **dom})

            viable = res.viable
            if viable.sum() < 20:
                continue
            feats = cheap_features(normalize(X[viable], inst.bounds), res.y[viable])
            failed = feats.pop("_failed_blocks", "")
            skipped = feats.pop("_skipped_blocks", "")
            if failed:
                print(f"    [{inst.name} n={budget} rep={rep}] bloques caidos: {failed}")
            if skipped and rep == 0:
                print(f"    [{inst.name} n={budget}] no identificables, omitidos: {skipped}")
            for name, val in feats.items():
                rows.append({"instance": inst.name, "budget": budget, "rep": rep,
                             "feature": name, "value": float(val)})
    return rows, dom_rows


def main() -> None:
    instances = load_sthe_all() + load_hen_all() + load_col_all() + load_cstr_all() + load_flash_all() + load_batch_all()
    all_rows, all_dom = [], []
    for inst in instances:
        print(f"{inst.name}  d={inst.d}")
        rows, dom_rows = run_instance(inst)
        all_rows += rows
        all_dom += dom_rows

    long = pd.DataFrame(all_rows)
    dom = pd.DataFrame(all_dom)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "features").mkdir(exist_ok=True)
    long.to_csv(RESULTS / "features" / "portfolio_long.csv", index=False)
    dom.to_csv(RESULTS / "features" / "portfolio_domain.csv", index=False)

    disp = dispersion_table(long)
    disp.to_csv(RESULTS / "features" / "portfolio_dispersion.csv", index=False)

    print(f"\n=== ESTABILIDAD (replicas Sobol independientes, CV <= {CV_THRESHOLD}) ===")
    summary = []
    for inst in instances:
        sub = disp[disp["instance"] == inst.name]
        for b in budgets_for(inst.d):
            g = gate(sub, b)
            g["instance"] = inst.name
            summary.append(g)
            print(f"  {inst.name:14s} n={b:4d}  {g['n_stable']:3d}/{g['n_features']:3d}"
                  f" = {g['frac_stable']:.1%}  -> {g['decision']}")

    # Features utilizables: estables en >= 80% de las instancias al presupuesto de trabajo
    # presupuesto de trabajo = el mas alto de cada instancia (40*d)
    work = {inst.name: budgets_for(inst.d)[-1] for inst in instances}
    at_work = disp[[work.get(r.instance) == r.budget for r in disp.itertuples()]]
    work_budget = "40*d"
    tab = usable_features(at_work, len(instances))
    tab.to_csv(RESULTS / "features" / "portfolio_usable.csv")
    usable = sorted(tab.index[tab["usable"]])
    print(f"\nFeatures utilizables a n={work_budget} "
          f"(cobertura>=80% Y estables en >=80% de esas instancias): "
          f"{len(usable)}/{len(tab)}")
    rechazadas = tab.index[(tab['stability'] >= 0.8) & ~tab['usable']]
    if len(rechazadas):
        print("  estables pero excluidas:")
        for f in rechazadas:
            razon = ("escala" if not tab.loc[f, 'scale_invariant']
                     else f"cobertura {tab.loc[f, 'coverage']:.0%}")
            print(f"    {f:42s} ({razon})")

    dom_work = dom[[work.get(r.instance) == r.budget for r in dom.itertuples()]]
    dom_summary = (dom_work
                   .groupby("instance")[["hc_rate", "flagged_rate",
                                         "spec_violation_rate", "clean_rate"]]
                   .mean())
    print(f"\n=== Descriptores de dominio (media sobre replicas, n={work_budget}) ===")
    print(dom_summary.to_string(float_format=lambda v: f"{v:.3f}"))

    (RESULTS / "portfolio_gate.json").write_text(json.dumps(
        {"cv_threshold": CV_THRESHOLD, "work_budget": work_budget,
         "gates": summary, "usable_features": usable, "work_budgets": work,
         "domain": dom_summary.reset_index().to_dict(orient="records")},
        indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(instances), figsize=(16, 5), sharey=True)
    for ax, inst in zip(np.atleast_1d(axes), instances):
        sub = disp[(disp["instance"] == inst.name) & (disp["budget"] == work[inst.name])]
        sub = sub.sort_values("cv")
        colors = ["#2c7fb8" if s else "#d95f02" for s in sub["stable"]]
        ax.barh(np.arange(len(sub)), sub["cv"].clip(upper=2.0), color=colors)
        ax.axvline(CV_THRESHOLD, color="k", ls="--", lw=1)
        ax.set_title(f"{inst.name}\nd={inst.d}, n={work[inst.name]}", fontsize=9)
        ax.set_xlabel("CV entre 5 réplicas")
        ax.set_yticks([])
    np.atleast_1d(axes)[0].set_ylabel("features ELA (ordenadas por CV)")
    fig.suptitle("Estabilidad de features ELA por instancia (presupuesto 40·d)")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "portfolio_stability.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "portfolio_stability.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
