"""D3 — Genera las tablas del material suplementario desde los datos congelados.

Cada tabla .tex de manuscrito/SI/tables/ se regenera desde el CSV/JSON que la
sostiene; el SI no contiene numeros escritos a mano. Correr tras cualquier
cambio en results/.

Uso:  ~/.venvs/la1/bin/python make_si_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "manuscrito" / "SI" / "tables"

SOURCES = {
    "STHE_CASE1": "Caputo et al. (2008)", "STHE_CASE2": "Caputo et al. (2008)",
    "STHE_CASE3": "Caputo et al. (2008)", "STHE_CASE4": "this work",
    "HEN_2H2C": "Yee \\& Grossmann (1990), Example 1",
    "HEN_3H3C": "this work$^{a}$",
    "HEN_5H5C": "this work",
    "COL_EASY": "this work", "COL_HARD": "this work",
    "COL_HIGHPURITY": "this work",
    "CSTR_N2": "Seborg et al. (2011)", "CSTR_N3": "Seborg et al. (2011)",
    "CSTR_N5": "Seborg et al. (2011)",
    "FLASH_S2": "this work (NIST Antoine)", "FLASH_S3": "this work (NIST Antoine)",
    "FLASH_S4": "this work (NIST Antoine)",
    "BATCH_P5": "this work", "BATCH_P10": "this work", "BATCH_P20": "this work",
}


def esc(s: str) -> str:
    return str(s).replace("_", "\\_")


def w(name: str, text: str) -> None:
    (OUT / name).write_text(text, encoding="utf-8")
    print(f"  {name}")


def t_lambda() -> None:
    d = json.loads((RESULTS / "lambda_sweep_summary.json").read_text())
    rows = "\n".join(
        f"{esc(r['instance'])} & {r['d_intra']:.1f} & {r['d_inter']:.2f} & "
        f"{r['ratio']:.2f} \\\\" for r in d["per_instance"])
    w("lambda_sweep.tex", f"""% Generada por make_si_tables.py desde results/lambda_sweep_summary.json
\\begin{{tabular}}{{lrrr}}
\\toprule
Instance & $d_\\mathrm{{intra}}$ & $d_\\mathrm{{inter}}$ & ratio \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
% factors {d['factors']}, ref {d['ref_factor']}, n_reps {d['n_reps']},
% feature set: {len(d['features_used'])} features (pre-invariance).
""")


def t_knobs() -> None:
    k = json.loads((RESULTS / "knob_comparison.json").read_text())
    lines = []
    label = {"lambda (x10^4)": "Penalty weight, factors 0.1 to 1000",
             "lambda (x10^2, banda plausible)": "Penalty weight, factors 1 to 100",
             "variante parametrica": "Parametric variant",
             "codificacion": "Encoding (one binary decision)"}
    for knob, fams in k.items():
        for fam, v in sorted(fams.items()):
            lines.append(f"{label[knob]} & {fam} & {v['d_knob']:.2f} & "
                         f"{v['d_case']:.2f} & {v['ratio']:.2f} & "
                         f"{v['n_features']} \\\\")
    w("knob_raw.tex", """% Generada por make_si_tables.py desde results/knob_comparison.json
\\begin{tabular}{llrrrr}
\\toprule
Implementation choice & Family & $d_\\mathrm{choice}$ & $d_\\mathrm{case}$ & ratio & $n_\\mathrm{feat}$ \\\\
\\midrule
""" + "\n".join(lines) + """
\\bottomrule
\\end{tabular}
""")


def t_stability() -> None:
    disp = pd.read_csv(RESULTS / "features" / "portfolio_dispersion.csv")
    usable = pd.read_csv(RESULTS / "features" / "portfolio_usable.csv",
                         index_col=0)
    import sys
    sys.path.insert(0, str(HERE))
    from la1.features import is_scale_invariant
    work = disp.groupby("instance")["budget"].max().rename("wb")
    d2 = disp.merge(work, on="instance")
    d2 = d2[d2.budget == d2.wb]
    st = (d2.groupby("feature")
            .agg(frac_stable=("stable", "mean"), n_inst=("stable", "size"),
                 median_cv=("cv", "median")))
    st["usable"] = st.index.map(lambda f: bool(usable.loc[f, "usable"])
                                if f in usable.index else False)
    st["inv"] = st.index.map(is_scale_invariant)
    # El filtro de invariancia solo se aplico a las features que pasan cobertura y
    # estabilidad; para las demas la celda queda vacia (is_scale_invariant devuelve True
    # por omision y marcarlas "yes" seria afirmar algo que no se evaluo).
    st["assessed"] = st.index.map(
        lambda f: bool(f in usable.index and usable.loc[f, "coverage"] >= 0.8
                       and usable.loc[f, "stability"] >= 0.8))
    assert int(st.assessed.sum()) == 26, int(st.assessed.sum())
    st = st.sort_values(["usable", "frac_stable"], ascending=[False, False])
    rows = "\n".join(
        f"{esc(f)} & {r.frac_stable:.2f} & {r.median_cv:.3f} & "
        f"{'yes' if r.usable else 'no'} & "
        f"{('yes' if r.inv else 'no') if r.assessed else ''} \\\\"
        for f, r in st.iterrows())
    w("stability.tex", f"""% Generada por make_si_tables.py desde results/features/portfolio_dispersion.csv
\\begin{{tabular}}{{lrrcc}}
\\toprule
Feature & stable frac. & median CV & usable & scale-inv. \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
""")


def t_instances() -> None:
    dom = pd.read_csv(RESULTS / "features" / "portfolio_domain.csv")
    bl = pd.read_csv(RESULTS / "baselines.csv")
    dmap = bl.groupby("instance")[["d", "budget"]].first()
    nvar = (bl[bl.instance.str.contains("_v")].instance
            .str.split("_v").str[0].value_counts() // 70)  # 7 opts x 10 seeds
    work = dom.groupby("instance")["budget"].max().rename("wb")
    d2 = dom.merge(work, on="instance")
    d2 = d2[d2.budget == d2.wb]
    agg = d2.groupby("instance")[["hc_rate", "flagged_rate",
                                  "spec_violation_rate", "clean_rate"]].mean()
    rows = []
    for inst in sorted(agg.index):
        a = agg.loc[inst]
        d = int(dmap.loc[inst, "d"]) if inst in dmap.index else "--"
        b = int(dmap.loc[inst, "budget"]) if inst in dmap.index else "--"
        nv = int(nvar.get(inst, 0))
        rows.append(f"{esc(inst)} & {d} & {b} & {nv} & {a.hc_rate:.3f} & "
                    f"{a.flagged_rate:.3f} & {a.spec_violation_rate:.3f} & "
                    f"{a.clean_rate:.3f} & {SOURCES.get(inst, '--')} \\\\")
    w("instances.tex", """% Generada por make_si_tables.py desde portfolio_domain.csv + baselines.csv
\\begin{tabular}{lrrrrrrrl}
\\toprule
Base case & $d$ & budget & var. & hidden & flagged & spec.\\ viol. & clean & case data \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
""")


def t_milp() -> None:
    opt = json.loads((RESULTS / "milp_optima.json").read_text())
    chk = json.loads((RESULTS / "milp_crosscheck.json").read_text())
    # Mejores diseños de la suite (run_milp_best_known.py, añadido el 2026-11-21)
    bk = json.loads((RESULTS / "milp_best_known.json").read_text())["casos"]
    rows = "\n".join(
        f"{c} & {opt[c]['milp_obj']:,.0f} & {chk[c]['sampled_min']:,.0f} ({chk[c]['ratio']:.1f}) & "
        f"{bk[c]['mejor_servicios_mas_fijo']:,.0f} ({bk[c]['razon_servicios_mas_fijo']:.3g}) & "
        f"{'holds' if chk[c]['bound_holds'] and bk[c]['cota_se_cumple'] else 'VIOLATED'} & "
        f"{bk[c]['tac_diseno_milp']:,.0f} & {bk[c]['tac_mejor']:,.0f} \\\\"
        for c in ("2H2C", "3H3C", "5H5C"))
    assert all(chk[c]["n_feasible"] == chk[c]["n_sample"] for c in ("2H2C", "3H3C", "5H5C"))
    w("milp.tex", f"""% Generada por make_si_tables.py desde milp_optima.json, milp_crosscheck.json y milp_best_known.json
\\begin{{tabular}}{{lrrrlrr}}
\\toprule
 & \\multicolumn{{4}}{{c}}{{Utility plus fixed cost}} & \\multicolumn{{2}}{{c}}{{Total annualized cost}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-7}}
Case & MILP optimum & sampled min. & best found & bound & MILP design & best found \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
% Utility + fixed cost = what HiGHS optimizes; sampled minimum over 4096 Sobol designs
% (seed 7) of the feasible-by-construction encoding, all feasible; best found = best-known
% design of the suite (results/v3/best_designs.json). Ratios to the MILP optimum in parentheses.
""")


def t_a5() -> None:
    d = json.loads((RESULTS / "v3" / "a5_null_control_v4b.json").read_text())
    rows = "\n".join(
        f"{c['p0']:.2f} & {c['sigma']:.1f} & {c['fpr_welch']:.4f} & "
        f"{c['fpr_stud_perm']:.4f} \\\\" for c in d["cells"])
    w("a5_calibration.tex", f"""% Generada por make_si_tables.py desde results/v3/a5_null_control_v4b.json
\\begin{{tabular}}{{rrrr}}
\\toprule
$p_0$ & $\\sigma$ & FPR Welch & FPR stud.\\ perm. \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
% {d['n_reps']} replicas por celda, alpha {d['alpha']}, banda {d['gate']},
% semilla maestra {d['master_seed']}. Veredicto: {d['verdict']}
""")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Tablas del SI:")
    t_lambda()
    t_knobs()
    t_stability()
    t_instances()
    t_milp()
    t_a5()


if __name__ == "__main__":
    main()


# --- S7: fase de endurecimiento (anadido en la pasada S3, 2026-08-01) ---

def t_a1() -> None:
    d = json.loads((RESULTS / "v3" / "stats_v3.json").read_text())
    rows = []
    for o, a in d["a1"].items():
        w = a["welch"]
        rows.append(f"{esc(o)} & {a['proc_frac']:.3f} & {a['bbob_frac']:.3f} & "
                    f"{w['diff']:+.3f} & {w['p']:.2e} & {a['stud_perm']['p']:.2e} & "
                    f"{'confirmatory' if a['role'].startswith('CONF') else 'exploratory'} \\\\")
    w_("a1_contrasts.tex", """% Generada desde results/v3/stats_v3.json
\\begin{tabular}{lrrrrrl}
\\toprule
Optimizer & proc.\\ share & BBOB share & $\\Delta$ cluster means & Welch $p$ & stud.\\ perm.\\ $p$ & role \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
""")


def t_b1() -> None:
    d = json.loads((RESULTS / "v3" / "b1_analysis.json").read_text())
    rows = []
    for lv in d["levels"]:
        L = d[f"level_{lv}"]
        g = L["gap_median"]
        rows.append(f"{lv}$\\times$ & {esc(L['best_variant'])} & "
                    f"{g[L['best_variant']]:.3f} & {g['PSO']:.3f} & "
                    f"{L['h2h_pso_wins']}/{L['n_untied']} & {L['p_bonf3']:.2f} \\\\")
    hen = d["hen_gap_by_level"]
    hrows = "\n".join(
        f"{lv}$\\times$ & {v['PSO']:.3f} & {min(v['IPOP'], v['BIPOP']):.3f} & "
        f"{v['CMA-ES']:.3f} \\\\" for lv, v in hen.items())
    w_("b1_budget.tex", """% Generada desde results/v3/b1_analysis.json
\\begin{tabular}{llrrrr}
\\toprule
Budget & best CMA-ES variant & its median gap & PSO gap & PSO h2h wins & sign $p{\\times}3$ \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\quad
\\begin{tabular}{lrrr}
\\toprule
\\multicolumn{4}{l}{HEN base cases only (median gap)} \\\\
Budget & PSO & best restart & plain \\\\
\\midrule
""" + hrows + """
\\bottomrule
\\end{tabular}
""")


def t_b4() -> None:
    d = json.loads((RESULTS / "v3" / "b4_analysis.json").read_text())
    rows = [f"PSO $n{{=}}{n}$ & {d[f'pso_{n}']['cma_wins']}/19 & "
            f"{d[f'pso_{n}']['pso_wins']}/19 \\\\" for n in (10, 20, 40, 80)]
    g = d["median_gap_by_config"]
    grows = [f"{esc(k.replace('_', ' '))} & {v:.3f} \\\\"
             for k, v in sorted(g.items())]
    w_("b4_popsize.tex", """% Generada desde results/v3/b4_analysis.json
\\begin{tabular}{lrr}
\\toprule
Config & CMA-ES wins & PSO wins \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\quad
\\begin{tabular}{lr}
\\toprule
Config & median gap \\\\
\\midrule
""" + "\n".join(grows) + """
\\bottomrule
\\end{tabular}
""")


def t_b3() -> None:
    fro = json.loads((RESULTS / "v3" / "b3_gate_frozen.json").read_text())
    exp = json.loads((RESULTS / "v3" / "b3_gate.json").read_text())
    alt = json.loads((RESULTS / "v3" / "b3_nn_lists.json").read_text())[
        "additional_without_earlier_undefined_features"]
    rows = []
    for fam in ("FLASH", "HEN", "COLUMN", "BATCH", "REACTOR", "STHE"):
        f, e = fro["concentration"][fam], exp["concentration"][fam]
        a1, a5 = alt["frozen"]["top2"][fam]["conc"], alt["expanded"]["top2"][fam]["conc"]
        rows.append(f"{fam} & {','.join(f['top2_funcs'])} & {f['top2_conc']:.0%} & "
                    f"{','.join(e['top2_funcs'])} & {e['top2_conc']:.0%} & "
                    f"{a1:.0%} & {a5:.0%} \\\\"
                    .replace('%', '\\%'))
    w_("b3_gate.tex", """% Generada desde results/v3/b3_gate_frozen.json, b3_gate.json y b3_nn_lists.json
\\begin{tabular}{lllllrr}
\\toprule
 & \\multicolumn{4}{c}{21 features} & \\multicolumn{2}{c}{19 features, conc.} \\\\
\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}
Family & top-2 (i1) & conc. & top-2 (i1 to i5) & conc. & i1 & i1 to i5 \\\\
\\midrule
""" + "\n".join(rows) + f"""
\\bottomrule
\\end{{tabular}}
% conjunto rugoso: {fro['n_rugged']} instancias (i1) y {exp['n_rugged']} (i1 a i5);
% d_inst/d_func mediana {exp['d_inst_over_d_func']['median']:.3f}
""")


w_ = w  # alias para las funciones nuevas



def t_verification() -> None:
    d = json.loads((RESULTS / "v3" / "model_verification.json").read_text())
    c = {x["family"]: x for x in d["checks"]}

    def sci(v: float) -> str:
        m, e = f"{v:.0e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"

    rea = c["REACTOR"]
    sw = rea["barrido_nominal"]
    n_ok = (rea["estables_que_vuelven"][0] + rea["inestables_que_se_alejan"][0]
            + sw["estables_ok"] + sw["inestables_ok"])
    n_st = (rea["estables_que_vuelven"][1] + rea["inestables_que_se_alejan"][1]
            + sw["estables"] + sw["inestables"])
    nominal = min(rea["estados_en_el_punto_nominal"], key=lambda e: abs(e["T"] - 350.0))
    rows = [
        "BATCH & closed-form solution of the consecutive first-order system & "
        f"max.\\ yield error {sci(c['BATCH']['max_abs_error_yield'])} over "
        f"{c['BATCH']['n_temperaturas']} constant-temperature profiles \\\\",
        "COLUMN & optimal reflux close to the Underwood minimum (Douglas, 1988) & "
        f"interior cost minimum at $R^*/R_{{\\min}} = "
        f"{c['COLUMN']['R_opt_sobre_Rmin']:.2f}$ \\\\",
        "COLUMN & first law around the column under constant molar overflow & "
        "$Q_{\\mathrm{cond}}-Q_{\\mathrm{reb}}=(1-q)F\\lambda$ within "
        f"{sci(c['COLUMN-E']['max_error_relativo'])} of $Q_{{\\mathrm{{cond}}}}$ over "
        f"{c['COLUMN-E']['n_disenos_evaluados']:,} designs \\\\",
        "REACTOR & steady states of the Seborg CSTR and their open-loop stability, "
        "against dynamic simulation & "
        f"nominal point recovered at {nominal['T']:.1f} K among "
        f"{len(rea['estados_en_el_punto_nominal'])} states; stability as simulated for "
        f"{n_ok} of {n_st} states; decay rate within "
        f"{sci(rea['decaimiento_vs_diferencias_finitas']['max_error'])} of finite "
        "differences \\\\",
        "FLASH & Rachford-Rice closure, bubble point, monotone vapor fraction & "
        f"closure error below {sci(c['FLASH']['max_error_cierre'])} over "
        f"{c['FLASH']['n_bifasicos']} two-phase states \\\\",
        "STHE & second law on the $\\varepsilon$-NTU rating & "
        f"no temperature cross in {c['STHE']['n_disenos_evaluados']:,} "
        "Sobol designs across the four cases \\\\",
        "HEN & MILP lower bound (previous section) & "
        "sampled minimum above the MILP optimum in 3/3 cases \\\\",
    ]
    w_("verification.tex", """% Generada desde results/v3/model_verification.json
\\begin{tabular}{p{0.13\\linewidth}p{0.42\\linewidth}p{0.36\\linewidth}}
\\toprule
Family & External anchor & Outcome \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
""")




def t_family() -> None:
    d = json.loads((RESULTS / "v3" / "family_sensitivity.json").read_text())["resultados"]
    NAMES = {"primario_19v24": "Base case vs.\\ function (primary)",
             "familia_6v24": "Family vs.\\ function",
             "simetrico_6v5": "Family vs.\\ BBOB class"}
    rows = []
    for g, label in NAMES.items():
        pso, cma = d["PSO"][g], d["CMA-ES"][g]
        rows.append(f"{label} & {pso['n_clusters'][0]} vs.\\ {pso['n_clusters'][1]} & "
                    f"{pso['diff']:+.3f} & {pso['p']:.3g} & "
                    f"{cma['diff']:+.3f} & {cma['p']:.3g} \\\\")
    icc = (f"% ICC proceso: PSO {d['PSO']['icc_proceso_por_familia']:.3f}, "
           f"CMA-ES {d['CMA-ES']['icc_proceso_por_familia']:.3f}; "
           f"BBOB: {d['PSO']['icc_bbob_por_clase']:.3f} / "
           f"{d['CMA-ES']['icc_bbob_por_clase']:.3f}")
    w_("family_sensitivity.tex", """% Generada desde results/v3/family_sensitivity.json
\\begin{tabular}{lccccc}
\\toprule
 & & \\multicolumn{2}{c}{PSO} & \\multicolumn{2}{c}{CMA-ES} \\\\
Grouping & Units & diff.\\ & $p$ & diff.\\ & $p$ \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
""" + icc + "\n")


def main_v3_extra() -> None:
    t_a1(); t_b1(); t_b4(); t_b3(); t_verification(); t_family()


if __name__ == "__main__":
    main_v3_extra()
