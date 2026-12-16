"""Tablas del SI para los analisis de sensibilidad anadidos tras el analisis principal (2026-10-30).

Cada tabla sale de un JSON de results/v3/ (ningun numero escrito a mano):
  sens_readings.tex   resumen por analisis: cuotas, contraste PSO, Holm, familia, tau
  sens_posthoc.tex    post-hoc de Friedman (21 pares, Holm) y Nemenyi
  sens_leaders.tex    lideres por caso base y probabilidades exactas por familia
  sens_family_gaps.tex brecha mediana por familia (PSO, CMA-ES), IC de semillas y
                      rango de las medianas por caso base
  sens_restarts.tex   reinicios IPOP/BIPOP por caso y nivel
  sens_boundary.tex   PSO con proyeccion frente a reflexion, por caso base
  sens_scaling.tex    CMA-ES guardado, con paso por variable y reescalado, por familia
  sens_hen_charge.tex mecanismo del cargo fijo en HEN (run_hen_fixed_charge.py)
  sens_ranks.tex      rangos medios por suite en las corridas principales y en la
                      lectura conjunta
  sens_tolerance.tex  perfil de tolerancia en la configuracion principal y con los dos
                      cambios (desde el 2026-11-21 sale de performance_profiles.json;
                      en BBOB la tolerancia es relativa a la precision f - f_opt)

Uso:  ~/.venvs/la1/bin/python make_si_sensitivity_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE / "results" / "v3"
OUT = HERE / "manuscrito" / "SI" / "tables"
OPTS = ["PSO", "CMA-ES", "DE", "SA", "GA", "NelderMead", "random"]
NAME = {"NelderMead": "Nelder-Mead"}
FAMS = ["STHE", "HEN", "COLUMN", "REACTOR", "FLASH", "BATCH"]


def J(name: str) -> dict:
    return json.loads((V3 / name).read_text())


def esc(s: str) -> str:
    return str(s).replace("_", "\\_")


def w(name: str, text: str) -> None:
    (OUT / name).write_text(text, encoding="utf-8")


def fp(p: float) -> str:
    """p con dos cifras significativas, en notacion del manuscrito."""
    if p >= 0.01:
        return f"{p:.2f}" if p >= 0.095 else f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def fp3(p: float) -> str:
    """p con tres decimales (Tabla 2 del texto principal)."""
    assert p >= 0.0005
    return f"{p:.3f}"


def pc(x: float) -> str:
    return f"{100 * x:.1f}"


def num(x: float, sig: int = 2, sign: bool = False) -> str:
    """Numero en modo matematico: signo menos tipografico, notacion x10^n si es
    pequeno, cifras significativas fijas."""
    import math
    if x == 0:
        body = "0"
    elif abs(x) < 1e-3:
        m, e = f"{x:.{sig - 1}e}".split("e")
        body = f"{m}\\times10^{{{int(e)}}}"
    else:
        dec = max(sig - 1 - int(math.floor(math.log10(abs(x)))), 0)
        body = f"{x:.{dec}f}"
    if sign and x > 0:
        body = "+" + body
    return f"${body}$"


def nat(name: str):
    """Orden natural: BATCH_P5 antes que BATCH_P10."""
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def t_readings() -> None:
    X = J("sensitivity_extras.json")["readings"]
    T = J("sens_tie_tolerance.json")["readings"]
    H = J("hen_fixed_charge.json")["suite_reading"]
    rows = []

    def row(label, sp, sc, sd, sg, pso_p, holm, famp, tau, ci, mr=None):
        fam = fp3(famp) if famp is not None else ""
        rk = (f"${mr['tau_no_random']:+.2f}$ [${mr['tau_ci95_cluster_bootstrap'][0]:.2f}$, "
              f"${mr['tau_ci95_cluster_bootstrap'][1]:.2f}$]" if mr is not None else "")
        rows.append(f"{label} & {pc(sp)} & {pc(sc)} & {pc(sd)} & {pc(sg)} & {fp3(pso_p)} & {fp3(holm)} & {fam} & "
                    f"${tau:+.2f}$ [${ci[0]:.2f}$, ${ci[1]:.2f}$] & {rk} \\\\")

    def from_x(key, label):
        r = X[key]
        row(label, r["share_process"]["PSO"], r["share_process"]["CMA-ES"],
            r["share_process"]["DE"], r["share_process"]["GA"],
            r["welch"]["PSO"]["p"], r["welch"]["PSO"]["p_holm7"],
            r["welch_family_unit"]["PSO"]["p"], r["tau_no_random"],
            r["tau_ci95_no_random_fresh_rng"], r["mean_rank"])

    def from_t(key, label):
        r = T[key]
        row(label, r["share_process"]["PSO"], r["share_process"]["CMA-ES"],
            r["share_process"]["DE"], r["share_process"]["GA"],
            r["welch_process_minus_bbob"]["PSO"]["p"],
            r["welch_process_minus_bbob"]["PSO"]["p_holm7"], None,
            r["tau"]["no_random"], r["tau"]["ci95_no_random_fresh_rng"])

    from_x("stored", "Main configuration")
    from_t("tol_1e-03_primary", "Ties at $10^{-3}$$^a$")
    from_t("tol_1e-02_primary", "Ties at $10^{-2}$$^a$")
    from_x("pso_reflect", "PSO reflection$^a$")
    from_x("pso_reflect_both", "PSO reflection, both suites")
    from_x("cmaes_stds", "CMA-ES per-variable step")
    from_x("cmaes_norm", "CMA-ES unit scale$^a$")
    if "cmaes_norm_both" in X:
        from_x("cmaes_norm_both", "CMA-ES unit scale, both suites")
    from_x("joint", "Both changes")
    from_x("joint_both", "Both changes, both suites")
    row("HEN saturating encoding$^a$", H["share_process"]["PSO"], H["share_process"]["CMA-ES"],
        H["share_process"]["DE"], H["share_process"]["GA"],
        H["welch_pso"]["p"], H["welch_pso"]["p_holm7"],
        H["welch_family_unit"]["PSO"]["p"], H["tau_no_random"],
        H["tau_ci95_no_random_fresh_rng"], H["mean_rank"])
    w("sens_readings.tex",
      "% Generada desde results/v3/sensitivity_extras.json, sens_tie_tolerance.json\n"
      "% y hen_fixed_charge.json (suite_reading)\n"
      "\\begin{tabular}{lrrrrrrrll}\n\\toprule\n"
      " & \\multicolumn{4}{c}{process share (\\%)} & \\multicolumn{3}{c}{PSO contrast $p$} & "
      "\\multicolumn{2}{c}{Kendall $\\tau$ [95\\% interval]} \\\\\n"
      "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n"
      "Analysis & PSO & CMA-ES & DE & GA & cases & Holm & families & win shares & mean ranks \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_hen_charge() -> None:
    H = J("hen_fixed_charge.json")
    C = H["cells"]
    arms = [("stored", "stored"), ("cf0", "no fixed charge"),
            ("saturating", "saturating encoding"), ("cf5500", "fixed charge of 3H3C")]
    order = ("PSO", "PSO-reflect", "CMA-ES", "DE")
    rows = []
    for net, d in (("2H2C", 8), ("3H3C", 27), ("5H5C", 75)):
        first = True
        for key, label in arms:
            c = C.get(f"{net}|{key}")
            if c is None:
                continue
            ex = " & ".join(num(c["excess_over_pso"][o], 2, True) for o in order[1:])
            un = " & ".join(f"{c['median_units'][o]:g}" for o in order)
            rows.append(f"{net + f' ($d={d}$)' if first else ''} & {label} & "
                        f"{c['median_best']['PSO']:,.0f} & {ex} & {un} \\\\".replace(",", "{,}"))
            first = False
        rows.append("\\addlinespace")
    rows = rows[:-1]
    w("sens_hen_charge.tex",
      "% Generada desde results/v3/hen_fixed_charge.json (cells)\n"
      "\\begin{tabular}{llrrrrrrrr}\n\\toprule\n"
      " & & median best, & \\multicolumn{3}{c}{excess over PSO with projection} & "
      "\\multicolumn{4}{c}{units in the best point, median} \\\\\n"
      "\\cmidrule(lr){4-6}\\cmidrule(lr){7-10}\n"
      "Network & arm & PSO proj. & PSO refl. & CMA-ES & DE & PSO proj. & PSO refl. & CMA-ES & DE \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_ranks() -> None:
    X = J("sensitivity_extras.json")["readings"]
    rows = []
    for o in OPTS:
        if o == "random":
            continue
        cells = []
        for key in ("stored", "joint_both"):
            m = X[key]["mean_rank"]
            cells += [f"{m['mean_rank_process'][o]:.2f}", f"{m['mean_rank_bbob'][o]:.2f}"]
        sh = X["stored"]
        rows.append(f"{NAME.get(o, o)} & {pc(sh['share_process'][o])} & {pc(sh['share_bbob'][o])} & "
                    + " & ".join(cells) + " \\\\")
    w("sens_ranks.tex",
      "% Generada desde results/v3/sensitivity_extras.json (readings.*.mean_rank)\n"
      "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
      " & \\multicolumn{2}{c}{win share (\\%), main runs} & "
      "\\multicolumn{2}{c}{mean rank, main runs} & "
      "\\multicolumn{2}{c}{mean rank, both variants} \\\\\n"
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
      "Optimizer & process & BBOB & process & BBOB & process & BBOB \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_tolerance() -> None:
    P = J("performance_profiles.json")["configuraciones"]
    eps = ["1e-09", "0.001", "0.01", "0.1"]
    head = {"stored": "Main configuration", "joint_both": "Both changes"}
    rows = []
    for cfg in ("stored", "joint_both"):
        if rows:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{head[cfg]}}}}} \\\\")
        for o in OPTS:
            if o == "random":
                continue
            cells = [pc(P[cfg][s]["fracciones"][e][o]) for s in ("process", "bbob") for e in eps]
            rows.append(f"{NAME.get(o, o)} & " + " & ".join(cells) + " \\\\")
    w("sens_tolerance.tex",
      "% Generada desde results/v3/performance_profiles.json (fracciones por configuracion)\n"
      "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
      " & \\multicolumn{4}{c}{process suite (\\% of 164 instances)} & "
      "\\multicolumn{4}{c}{BBOB (\\% of 1{,}080 instances)} \\\\\n"
      "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
      "Optimizer & $10^{-9}$ & $10^{-3}$ & $10^{-2}$ & $10^{-1}$ & "
      "$10^{-9}$ & $10^{-3}$ & $10^{-2}$ & $10^{-1}$ \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_posthoc() -> None:
    A = J("a2_posthoc.json")["i_friedman_posthoc"]
    pairs = sorted(A["pairs"].items(), key=lambda kv: kv[1]["p"])
    rows = []
    for name, v in pairs:
        a, b = name.split(" vs ")
        rows.append(f"{NAME.get(a, a)} vs {NAME.get(b, b)} & {num(v['rank_diff'], 3, True)} & "
                    f"{num(v['z'], 3, True)} & {fp(v['p'])} & {fp(v['p_holm'])} \\\\")
    mr = " , ".join(f"{NAME.get(o, o)} {A['mean_ranks'][o]:.2f}" for o in OPTS)
    w("sens_posthoc.tex",
      "% Generada desde results/v3/a2_posthoc.json (i_friedman_posthoc)\n"
      f"% rangos medios: {mr}\n"
      "\\begin{tabular}{lrrrr}\n\\toprule\n"
      "Pair & mean-rank difference & $z$ & $p$ & Holm $p$ \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_leaders() -> None:
    L = J("sensitivity_extras.json")["leadership"]
    G = J("a2_posthoc.json")["iii_family_gaps"]
    fam_of = lambda c: c.split("_")[0].replace("COL", "COLUMN").replace("CSTR", "REACTOR")
    rows, rows_g = [], []
    for f in FAMS:
        cases = sorted((c for c in L["base_case_leader"] if fam_of(c) == f), key=nat)
        lead = ", ".join(f"{esc(c.split('_', 1)[1])}: "
                         f"{NAME.get(L['base_case_leader'][c], L['base_case_leader'][c])}"
                         for c in cases)
        probs = ", ".join(f"{NAME.get(o, o)} {p:.2f}"
                          for o, p in sorted(L["exact_leader_prob"][f].items(),
                                             key=lambda kv: -kv[1]))
        rows.append(f"{f} & {NAME.get(L['point_leader'][f], L['point_leader'][f])} & "
                    f"{lead} & {probs} \\\\")
        for o in ("CMA-ES", "DE", "PSO"):
            ci = G["ci95_seed_bootstrap"][f][o]
            med = [L["base_case_median_gap"][o][c] for c in cases]
            rows_g.append(f"{f if o == 'CMA-ES' else ''} & {o} & {num(G['point'][f][o])} & "
                          f"[{num(ci[0])}, {num(ci[1])}] & [{num(min(med))}, {num(max(med))}] \\\\")
    w("sens_leaders.tex",
      "% Generada desde results/v3/sensitivity_extras.json (leadership)\n"
      "\\begin{tabular}{ll>{\\raggedright\\arraybackslash}p{5.2cm}"
      ">{\\raggedright\\arraybackslash}p{3.4cm}}\n\\toprule\n"
      "Family & pooled leader & base-case leaders & exact leader probability \\\\\n\\midrule\n"
      + "\n\\addlinespace\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    w("sens_family_gaps.tex",
      "% Generada desde results/v3/a2_posthoc.json (iii_family_gaps) y\n"
      "% results/v3/sensitivity_extras.json (leadership.base_case_median_gap)\n"
      "\\begin{tabular}{llrcc}\n\\toprule\n"
      "Family & optimizer & median gap & 95\\% seed interval & range of base-case medians \\\\\n"
      "\\midrule\n" + "\n".join(rows_g) + "\n\\bottomrule\n\\end{tabular}\n")


def t_restarts() -> None:
    R = J("sensitivity_extras.json")["restarts"]["cells"]
    keys = sorted({k.rsplit("|", 1)[0] for k in R},
                  key=lambda k: (not k.startswith("HEN"), nat(k.split("|")[0]), int(k.split("|L")[1])))
    rows = []
    for k in keys:
        case, lv = k.split("|L")
        if f"{k}|IPOP" not in R or f"{k}|BIPOP" not in R:
            print(f"  AVISO: celda incompleta omitida: {k}")
            continue
        i, b = R[f"{k}|IPOP"], R[f"{k}|BIPOP"]
        rows.append(f"{esc(case)} & {lv}$\\times$ & "
                    f"{i['restarts_median']:g} [{i['restarts_min']}, {i['restarts_max']}] & "
                    f"{b['restarts_median']:g} [{b['restarts_min']}, {b['restarts_max']}] & "
                    f"{i['restarts_ge2_iter_median']:g} & {i['n_seeds_with_restart']} & "
                    f"{i['n_seeds_improved_after_first_run']} & {b['n_seeds_small_regime']} \\\\")
    w("sens_restarts.tex",
      "% Generada desde results/v3/sensitivity_extras.json (restarts.cells),\n"
      "% que lee results/v3/b1_restart_counts.csv\n"
      "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
      " & & \\multicolumn{2}{c}{restarts, median [range]} & IPOP restarts & "
      "IPOP seeds & IPOP seeds & BIPOP seeds \\\\\n"
      "Case & budget & IPOP & BIPOP & $\\geq 2$ iterations, median & restarted & improved & small runs \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_boundary() -> None:
    P = J("pso_boundary.json")
    bk = P["part_a"]["best_known_point"]["per_base_case"]
    pc_ = P["part_b"]["per_base_case_gap"]["per_case"]
    pa = P["part_a"]["per_base_case_mean_frac_bound"]
    rows = []
    for case in sorted(pc_, key=nat):
        g = pc_[case]
        bkf = bk[case]["frac_bound"] if isinstance(bk[case], dict) else bk[case]
        ppso = pa[case]["PSO"] if isinstance(pa[case], dict) else pa[case]
        who = bk[case]["found_by"]
        f3 = bk[case]["frac_bound_extra"]["0.001"]
        rows.append(f"{esc(case)} & {who} & {bkf:.2f} & {f3:.2f} & {ppso:.2f} & {num(g['median_paired_gap'], 2, True)} & "
                    f"{g['seeds_reflect_better']} & {g['seeds_reflect_worse']} & "
                    f"{fp(g['sign_test_seeds_p_holm19'])} \\\\")
    w("sens_boundary.tex",
      "% Generada desde results/v3/pso_boundary.json (part_a, part_b.per_base_case_gap)\n"
      "\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
      " & best known & \\multicolumn{3}{c}{coordinates at a bound} & median gap & "
      "\\multicolumn{2}{c}{reflection, seeds} & \\\\\n"
      "\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}\n"
      "Base case & found by & best & best, $10^{-3}$ & PSO best & refl.\\ minus proj. & better & worse & "
      "Holm $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_scaling() -> None:
    C = J("cmaes_normalized.json")["per_family"]
    rows = []
    for f in FAMS:
        r = C[f]
        g = r["median_gap_statsv3_ref"]
        s = r["win_share_cmaes"]
        rows.append(f"{f} & {r['n_instances']} & {pc(s['stored'])} & {pc(s.get('stds', float('nan')))} & "
                    f"{pc(s['norm'])} & {num(g['CMA-ES'])} & {num(g.get('CMA-ES-stds', float('nan')))} & "
                    f"{num(g['CMA-ES-norm'])} & {num(g['PSO'])} \\\\")
    w("sens_scaling.tex",
      "% Generada desde results/v3/cmaes_normalized.json (per_family)\n"
      "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
      " & & \\multicolumn{3}{c}{CMA-ES family share (\\%)} & "
      "\\multicolumn{4}{c}{median relative gap} \\\\\n"
      "\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}\n"
      "Family & instances & stored & per-variable step & unit scale & stored & "
      "per-variable step & unit scale & PSO \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    t_readings()
    t_posthoc()
    t_leaders()
    t_restarts()
    t_boundary()
    t_scaling()
    t_hen_charge()
    t_ranks()
    t_tolerance()
    print("-> manuscrito/SI/tables/sens_*.tex")


if __name__ == "__main__":
    main()
