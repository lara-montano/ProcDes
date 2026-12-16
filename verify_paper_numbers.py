"""E1 — Verifica que cada numero citado en el manuscrito exista en los artefactos.

Es el criterio de reproduccion del plan_v3 §E1 ("todos los numeros citados
identicos a la precision reportada") convertido en test ejecutable, y ademas
una regresion permanente: si una edicion futura del .tex desincroniza un
numero, esto lo caza.

Cada entrada declara: el patron que debe aparecer en main.tex, y el valor
esperado calculado DESDE el artefacto. No se comparan cadenas contra cadenas
escritas a mano: el valor esperado se formatea desde el JSON en el momento.

Uso:  ~/.venvs/la1/bin/python verify_paper_numbers.py
Salida distinta de cero si algun numero no cuadra.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 2026-11-24: los blancos se unifican para que un salto de linea no oculte una cifra.
TEX = re.sub(r"\s+", " ", (HERE / "manuscrito" / "main.tex").read_text(encoding="utf-8"))
# 2026-11-21 (M3): parte del texto paso al SI; sus cifras calculadas se verifican alli.
SITEX = re.sub(r"\s+", " ", (HERE / "manuscrito" / "SI" / "SI.tex").read_text(encoding="utf-8"))
V3 = HERE / "results" / "v3"
R = HERE / "results"

S = json.loads((V3 / "stats_v3.json").read_text())
B1 = json.loads((V3 / "b1_analysis.json").read_text())
B4 = json.loads((V3 / "b4_analysis.json").read_text())
GATE = json.loads((V3 / "b3_gate.json").read_text())
GATEF = json.loads((V3 / "b3_gate_frozen.json").read_text())
A5 = json.loads((V3 / "a5_null_control_v4b.json").read_text())
ISP = json.loads((V3 / "instance_space_v3.json").read_text())
MILP = json.loads((R / "milp_crosscheck.json").read_text())
DISP = json.loads((R / "dispersion_all.json").read_text())
KNOB = json.loads((R / "knob_comparison.json").read_text())
EFF = json.loads((V3 / "effect_sizes.json").read_text())
NNW = json.loads((V3 / "nearest_winner.json").read_text())["configurations"]

checks: list[tuple[str, str, str]] = []   # (etiqueta, patron regex, fuente)
checks_si: list[tuple[str, str, str]] = []   # lo mismo, buscado en SI.tex
# LIMITACION CONOCIDA (auditoria adversarial 2026-08-03, hallazgos 4/18): los
# patrones cortos (p.ej. un solo numero de 2 decimales) pueden matchear en mas
# de un lugar del .tex; el check pasa si el valor aparece EN ALGUN lugar, no
# necesariamente en la frase correcta. Los p confirmatorios usan patrones
# derivados del artefacto; para el resto, la defensa es la revision semantica
# de contexto que hizo la auditoria, no este script.


def pct(x: float, dec: int = 1) -> str:
    return f"{100*x:.{dec}f}"


def _fmt_thousands(x: float) -> str:
    """Numero con separador LaTeX $1{,}234$ como aparece en el manuscrito."""
    s = f"{round(x):,}".replace(",", r"\{,\}")
    return s


def add(label: str, pattern: str, source: str) -> None:
    checks.append((label, pattern, source))


# --- A1: fracciones y contraste confirmatorio -------------------------------
a1 = S["a1"]
add("CMA-ES share BBOB", rf"\\SI\{{{pct(a1['CMA-ES']['bbob_frac'])}\}}", "stats_v3.a1")
add("CMA-ES share proceso", rf"\\SI\{{{pct(a1['CMA-ES']['proc_frac'])}\}}", "stats_v3.a1")
add("PSO share BBOB", rf"\\SI\{{{pct(a1['PSO']['bbob_frac'])}\}}", "stats_v3.a1")
add("PSO share proceso", rf"\\SI\{{{pct(a1['PSO']['proc_frac'])}\}}", "stats_v3.a1")
add("PSO diff clusters", rf"\$?{a1['PSO']['welch']['diff']:.3f}\$?", "stats_v3.a1.welch")
def _p_dec(v: float):
    """p con dos cifras significativas: decimal si es >= 1e-3 (0.066, 0.0044), si no None."""
    m, e = f"{v:.1e}".split("e"); e = int(e)
    if e >= 0:
        return m
    if e >= -3:
        return "0." + "0" * (-e - 1) + m.replace(".", "")
    return None


def _sci(v: float) -> str:
    """p en notacion del manuscrito (regex): 0.066 o 0.0044 si p >= 1e-3, 1.2\\times10^{-16} si no."""
    d = _p_dec(v)
    if d is not None:
        return r"(?<![\d.])" + d.replace(".", chr(92) + ".") + r"(?!\d)"
    m, e = f"{v:.1e}".split("e")
    return rf"{m.replace('.', chr(92)+'.')}\\times10\^\{{{int(e)}\}}"


add("PSO Welch p", _sci(a1["PSO"]["welch"]["p"]), "stats_v3.a1.PSO.welch.p")
add("PSO stud-perm p", _sci(a1["PSO"]["stud_perm"]["p"]), "stats_v3.a1.PSO.stud_perm.p")
add("CMA-ES diff", rf"\-{abs(a1['CMA-ES']['welch']['diff']):.3f}", "stats_v3.a1")
add("GA share BBOB", rf"\\SI\{{{pct(a1['GA']['bbob_frac'])}\}}", "stats_v3.a1")

# --- A2: tau y tests de casos base ------------------------------------------
tau = S["a2_tau"]
add("tau sin random", rf"\-?{abs(tau['tau_no_random']):.2f}", "stats_v3.a2_tau")
add("Friedman p", _sci(S["a2_friedman_base"]["p"]), "stats_v3.a2_friedman_base")
assert EFF["friedman"]["p"] == S["a2_friedman_base"]["p"]
add("Friedman chi2", rf"\\chi\^2_{EFF['friedman']['df']}={EFF['friedman']['chi2']:.1f}\$", "effect_sizes.friedman")
add("Friedman W de Kendall", rf"coefficient\s+of\s+concordance\s+\${EFF['friedman']['kendall_W']:.2f}\$", "effect_sizes.friedman")

# Descomposicion de tau en pares concordantes/discordantes. Se DERIVA de las
# mismas fracciones de a1 (no se guarda en el JSON), de modo que el texto no
# puede desviarse del artefacto sin que este check falle.
import itertools as _it
_o = [o for o in S["a1"] if o != "random"]
_bb = [S["a1"][o]["bbob_frac"] for o in _o]
_pr = [S["a1"][o]["proc_frac"] for o in _o]
_C = sum((_bb[i]-_bb[j])*(_pr[i]-_pr[j]) > 0 for i, j in _it.combinations(range(len(_o)), 2))
_D = sum((_bb[i]-_bb[j])*(_pr[i]-_pr[j]) < 0 for i, j in _it.combinations(range(len(_o)), 2))
add("tau: pares totales", rf"of the {_C+_D} pairs", "derivado de stats_v3.a1")
add("tau: concordantes", rf"agree\s+on\s+the\s+order\s+of\s+{_C}\s+of\s+the\s+15\s+pairs", "derivado de stats_v3.a1")
add("tau: discordantes", rf"and\s+disagree\s+on\s+{_D}\.", "derivado de stats_v3.a1")
add("casos base en abstract", rf"{S['n_clusters'][0]} base cases", "stats_v3.n_clusters")
# v5 (2026-10-30): el Wilcoxon citado es el de la brecha relativa (a2_posthoc);
# el de medianas crudas (0.59) pasaba en falso con el 0.59 de la tabla de perillas.
_A2 = json.loads((V3 / "a2_posthoc.json").read_text())
_wx = _A2["ii_wilcoxon_gap_pso_cmaes"]
add("Wilcoxon PSO-CMAES (brecha)",
    rf"\$W={_wx['stat']:.0f}\$,\s+exact\s+\$p={_wx['p']:.2f}\$", "a2_posthoc.ii")
add("Wilcoxon PSO-CMAES: r", rf"exact\s+\$p={_wx['p']:.2f}\$,\s+\$r={EFF['pso_vs_cmaes_gap']['stored']['r']:.2f}\$;", "effect_sizes")
add("Wilcoxon: casos con menor brecha",
    rf"PSO\s+has\s+the\s+lower\s+gap\s+on\s+{_wx['n_pso_lower_gap']}\s+cases\s+and\s+CMA-ES\s+on\s+{_wx['n_cmaes_lower_gap']}",
    "a2_posthoc.ii")
add("head-to-head PSO", rf"{S['pso_beats_cmaes']}\s+of\s+the\s+{S['n_proc']}\s+instances",
    "stats_v3.pso_beats_cmaes")

# --- rugged ------------------------------------------------------------------
r = S["rugged_exploratory"]
add("rugged PSO", rf"{r['pso_rugged']}\$? of \$?{r['n_rugged']}", "stats_v3.rugged")
add("rugged otros", rf"{r['pso_other']}\$? of \$?{r['n_other']}", "stats_v3.rugged")
add("rugged OR", rf"{r['or']:.1f}", "stats_v3.rugged.or")

# --- siluetas ----------------------------------------------------------------
sil = S["silhouettes_v3"]
assert set(sil) == {"pca2d", "pls2d", "full"} and all(v < 0 for v in sil.values()), sil
add("silueta pca2d", rf"\$-{abs(sil['pca2d']):.2f}\$\s+under\s+principal\s+component", "stats_v3.silhouettes_v3")
add("silueta pls2d", rf"\$-{abs(sil['pls2d']):.2f}\$\s+under\s+a\s+supervised", "stats_v3.silhouettes_v3")
add("silueta full", rf"full\s+21-feature\s+space\s+\(\$-{abs(sil['full']):.2f}\$\)", "stats_v3.silhouettes_v3")

# --- B1 ----------------------------------------------------------------------
hen = B1["hen_gap_by_level"]
add("B1 PSO gap HEN", rf"{hen['1']['PSO']:.3f}", "b1.hen_gap_by_level")
add("B1 restart HEN 16x", rf"{min(hen['16']['IPOP'], hen['16']['BIPOP']):.2f}",
    "b1.hen_gap_by_level")
add("B1 IPOP gap 16x", rf"{B1['level_16']['gap_median']['IPOP']:.3f}", "b1.level_16")
add("B1 PSO gap 16x", rf"{B1['level_16']['gap_median']['PSO']:.3f}", "b1.level_16")
add("B1 h2h 1x", rf"{B1['level_1']['h2h_pso_wins']} of \$?{B1['level_1']['n_untied']}",
    "b1.level_1")

# --- B4 ----------------------------------------------------------------------
g = B4["median_gap_by_config"]
add("B4 PSO rango bajo", rf"{min(v for k, v in g.items() if k.startswith('PSO')):.3f}",
    "b4.median_gap_by_config")
add("B4 GA rango bajo", rf"{min(v for k, v in g.items() if k.startswith('GA')):.3f}",
    "b4.median_gap_by_config")

# --- gate B3 / mapeo ---------------------------------------------------------
for fam in ("FLASH", "HEN", "COLUMN", "BATCH", "REACTOR", "STHE"):
    e = GATE["concentration"][fam]["top2_conc"]
    f = GATEF["concentration"][fam]["top2_conc"]
    add(f"conc i1-i5 {fam}", rf"{round(100*e)}\\%", "b3_gate")
    add(f"conc i1 {fam}", rf"{round(100*f)}\\%", "b3_gate_frozen")
add("d_inst/d_func", rf"{GATE['d_inst_over_d_func']['median']:.2f}", "b3_gate")
add("n rugged set", rf"{GATE['n_rugged']}", "b3_gate.n_rugged")

# --- A5 ----------------------------------------------------------------------
lo = min(c["fpr_welch"] for c in A5["cells"])
hi = max(c["fpr_welch"] for c in A5["cells"])
add("A5 banda FPR", rf"{lo:.3f}, {hi:.3f}", "a5_v4.cells")

# --- B2 (bbob-constrained) ---------------------------------------------------
B2 = json.loads((V3 / "b2_analysis.json").read_text())
add("B2 CMA-ES constrained", rf"\\SI\{{{pct(B2['share_constrained']['CMA-ES'])}\}}", "b2.share")
add("B2 PSO constrained", rf"\\SI\{{{pct(B2['share_constrained']['PSO'])}\}}", "b2.share")
add("B2 L1 bbob", rf"profiles\s+rises\s+from\s+\${B2['l1_shares_process_vs_bbob']:.2f}\$", "b2.l1_bbob")
add("B2 L1 constrained", rf"rises\s+from\s+\$\d\.\d\d\$\s+to\s+\${B2['l1_shares_process_vs_constrained']:.2f}\$", "b2.l1_cons")
add("B2 tau constrained", rf"{B2['tau_process_vs_constrained']:.2f}", "b2.tau")
add("B2 n instancias", rf"{B2['n_instances']}", "b2.n_instances")

# --- B2 features (via independiente) ------------------------------------------
B2F = json.loads((V3 / "b2_features_analysis.json").read_text())
add("B2F dist bbob", rf"{B2F['median_dist_process_to_bbob']:.2f}", "b2f")
add("B2F dist constrained", rf"{B2F['median_dist_process_to_constrained']:.2f}", "b2f")
add("B2F nn share", rf"\\SI\{{{100*B2F['nn_share_constrained']:.0f}\}}", "b2f.nn_share")

# --- conteos estructurales ---------------------------------------------------
add("n proceso", rf"{S['n_proc']}", "stats_v3.n_proc")
add("n BBOB", r"1\{,\}080", "stats_v3.n_bbob")
add("n semillas", rf"{S['n_seeds']} seeds", "stats_v3.n_seeds")


# =============================================================================
# Cobertura ampliada (auditoria de numeros del 2026-08-03)
# =============================================================================

# --- instance space (artefacto v3: 1,080 BBOB) ------------------------------
add("IS razon entre/dentro", rf"\${ISP['ratio_between_within']:.2f}\$", "instance_space_v3")
add("IS vecino propio", rf"\${ISP['nn_process_is_process']}\$ of \${ISP['n_process']}\$",
    "instance_space_v3")

# --- cross-check MILP -------------------------------------------------------
# 2026-11-21 (M3): las cifras del cotejo con muestras pasaron a la tabla del SI, que
# make_si_tables.py escribe desde milp_crosscheck.json; el texto conserva la afirmacion.
for _c in ("2H2C", "3H3C", "5H5C"):
    assert MILP[_c]["sampled_min"] > MILP[_c]["milp_obj"], _c

# --- empates ----------------------------------------------------------------
add("empates proceso", rf"produce[sd]\s+{S['ties']['process'] + S['ties']['bbob']}\s+median\s+ties,\s+{S['ties']['process']}\s+on\s+a\s+process\s+instance", "stats_v3.ties")
add("empates bbob", rf"and\s+{S['ties']['bbob']}\s+on\s+synthetic\s+ones", "stats_v3.ties")

# --- conjunto rugoso --------------------------------------------------------
_rg = S["rugged_exploratory"]
add("rugoso PSO", rf"\${_rg['pso_rugged']}\$ of \${_rg['n_rugged']}\$", "stats_v3.rugged")
add("rugoso resto", rf"\${_rg['pso_other']}\$ of \${_rg['n_other']}\$", "stats_v3.rugged")
add("rugoso odds ratio", rf"odds\s+ratio\s+\${_rg['or']:.1f}\$", "stats_v3.rugged")

# --- brechas por familia (HEN, la excepcion) --------------------------------
_fg = S["a2_family_gaps"]
add("gap HEN CMA-ES", rf"{_fg['CMA-ES']['HEN']:.2f}", "stats_v3.a2_family_gaps")
add("gap HEN PSO", rf"{_fg['PSO']['HEN']:.2f}", "stats_v3.a2_family_gaps")

# --- contrastes exploratorios ------------------------------------------------
for _o, _lbl in (("CMA-ES", "CMA-ES"), ("GA", "GA"), ("DE", "DE"), ("SA", "SA")):
    add(f"p exploratorio {_lbl}", rf"p={a1[_o]['welch']['p']:.3f}".replace(".", r"\."),
        f"stats_v3.a1.{_o}.welch.p")
add("GA share proceso", rf"\\SI\{{{pct(a1['GA']['proc_frac'])}\}}", "stats_v3.a1")
add("DE diff", rf"\+{a1['DE']['welch']['diff']:.3f}", "stats_v3.a1")
add("GA diff", rf"\-{abs(a1['GA']['welch']['diff']):.3f}", "stats_v3.a1")

# --- presupuesto (B1) -------------------------------------------------------
add("B1 PSO gap 1x", rf"\(\${B1['level_1']['gap_median']['PSO']:.3f}\$\s+at\s+the\s+standard\s+budget", "b1.level_1")
add("B1 PSO gap 16x", rf"{B1['level_16']['gap_median']['PSO']:.3f}", "b1.level_16")
add("B1 IPOP gap 16x", rf"{B1['level_16']['gap_median']['IPOP']:.3f}", "b1.level_16")
add("B1 HEN PSO", rf"{B1['hen_gap_by_level']['1']['PSO']:.3f}", "b1.hen_gap_by_level")
add("B1 HEN restart 1x", rf"{B1['hen_gap_by_level']['1']['IPOP']:.2f}", "b1.hen_gap_by_level")
add("B1 HEN restart 16x", rf"{B1['hen_gap_by_level']['16']['IPOP']:.2f}", "b1.hen_gap_by_level")
add("B1 sign p", rf"{B1['level_1']['p_sign']:.1f}", "b1.level_1.p_sign")

# --- poblacion (B4) ---------------------------------------------------------
_mg = B4["median_gap_by_config"]
add("B4 PSO rango", rf"median\s+gap\s+stayed\s+between\s+\${min(_mg[f'PSO_{p}'] for p in (10,20,40,80)):.3f}\$\s+and\s+"
    rf"\${max(_mg[f'PSO_{p}'] for p in (10,20,40,80)):.3f}\$", "b4")
add("B4 GA rango bajo", rf"{min(_mg[f'GA_{p}'] for p in (10,20,40,80)):.3f}", "b4")
add("B4 GA rango alto", rf"{max(_mg[f'GA_{p}'] for p in (10,20,40,80)):.3f}", "b4")

# --- mapeo por familia (gate B3) --------------------------------------------
for _f in ("HEN", "COLUMN", "FLASH", "BATCH", "STHE", "REACTOR"):
    add(f"gate n {_f}", rf"{GATE['concentration'][_f]['n']}", f"b3_gate.{_f}.n")

# --- concentraciones del mapeo por familia (gate B3) ------------------------
# el TEXTO cita la concentracion de la funcion top-1 para FLASH/BATCH y la
# top-2 para HEN/COLUMN/STHE/REACTOR; la TABLA lista ambas en formato llano.
for _f, _fld in (("HEN", "top2_conc"), ("COLUMN", "top2_conc"),
                 ("FLASH", "top1_conc"), ("BATCH", "top2_conc"),
                 ("STHE", "top2_conc"), ("REACTOR", "top2_conc")):
    _c = GATE["concentration"][_f][_fld]
    if _f == "FLASH":
        # 2026-12-16: el texto ya no cita esta cifra; el patron \SI{100} pasaba
        # solo por el \SI{100}{\liter} del reactor. Se busca en la fila de la Tabla 5.
        add(f"gate tabla {_f}", rf"FLASH\s+&\s+\d+\s+&\s+\\texttt\{{f11\}}[^&]*&\s+{100*_c:.0f}\\%",
            f"b3_gate.{_f}.{_fld}")
        continue
    add(f"gate texto {_f}", rf"\\SI\{{{100*_c:.0f}\}}", f"b3_gate.{_f}.{_fld}")
for _f in ("HEN", "COLUMN", "BATCH", "REACTOR", "STHE"):
    _e, _fr = GATE["concentration"][_f], GATEF["concentration"][_f]
    add(f"tabla i1 {_f}", rf"{100*_fr['top2_conc']:.0f}\\%", f"b3_gate_frozen.{_f}")
    add(f"tabla i1-i5 {_f}", rf"{100*_e['top2_conc']:.0f}\\%", f"b3_gate.{_f}")

# --- conteo de features -----------------------------------------------------
import pandas as _pd
_u = _pd.read_csv(R / "features" / "portfolio_usable.csv", index_col=0)
add("features crudas", str(len(_u)) + r" raw\s+features", "portfolio_usable.csv")
add("features utilizables", rf"to {int(_u.usable.sum())}\.", "portfolio_usable.csv")

# --- fracciones de estado (por instancia, presupuesto mayor) ----------------
_dom = _pd.read_csv(R / "features" / "portfolio_domain.csv")
_wb = _dom.groupby("instance")["budget"].max().rename("wb")
_d2 = _dom.merge(_wb, on="instance")
_d2 = _d2[_d2.budget == _d2.wb]
_ag = _d2.groupby("instance")[["hc_rate", "clean_rate"]].mean()
add("hidden max", rf"{_ag.hc_rate.max():.3f}", "portfolio_domain.hc_rate")
add("clean max", rf"{_ag.clean_rate.max():.3f}", "portfolio_domain.clean_rate")

# --- HENYG (control de codificacion) ----------------------------------------
# OJO: la fuente correcta es la corrida v3 de 30 semillas, NO results/henyg_check.json,
# que quedo con 10 semillas y da 1.31/1.65. La auditoria del 2026-08-03 lo detecto.
_hb = _pd.read_csv(V3 / "baselines_process_30seeds.csv")
_h = _hb[_hb.instance.str.startswith("HENYG")]
_hm = _h.groupby(["instance", "optimizer"]).best.median().unstack()
_hbest = _hm.min(axis=1)
_hrel = _hm.sub(_hbest, axis=0).div(_hbest.abs().where(_hbest.abs() > 0, 1), axis=0)
add("HENYG gap d=27", rf"{_hrel.loc['HENYG_3H3C', 'CMA-ES']:.2f}", "baselines_process_30seeds")
add("HENYG gap d=75", rf"{_hrel.loc['HENYG_5H5C', 'CMA-ES']:.2f}", "baselines_process_30seeds")

# --- DE: degradacion con poblacion ------------------------------------------
add("B4 DE factor", rf"{_mg['DE_80'] / _mg['DE_20']:.1f}\\times", "b4.median_gap_by_config")

# --- perillas (tabla 3) -----------------------------------------------------
_KROW = {"lambda (x10^4)": r"Penalty\s+weight\s+\(\$\\times\s+0\.1\$\s+to\s+\$\\times\s+1000\$\)",
         "lambda (x10^2, banda plausible)": r"Penalty\s+weight\s+\(\$\\times\s+1\$\s+to\s+\$\\times\s+100\$\)",
         "variante parametrica": r"Parametric\s+variant", "codificacion": r"Encoding\s+\(one\s+binary\s+decision\)"}
_KCOL = ("HEN", "STHE", "COLUMN", "REACTOR", "BATCH")
assert set(KNOB) == set(_KROW), sorted(KNOB)
for _k, _fams in KNOB.items():
    _cells = [f"{_fams[_f]['ratio']:.2f}" if _f in _fams else "" for _f in _KCOL]
    add(f"perilla {_k[:12]}", _KROW[_k] + "".join(r"\s*&\s*" + re.escape(c) for c in _cells) + r"\s*\\\\",
        "knob_comparison")


# --- auditoria adversarial 2026-08-03: sensibilidad por familia -------------
FAM = json.loads((V3 / "family_sensitivity.json").read_text())["resultados"]
add("ICC PSO por familia", rf"\${FAM['PSO']['icc_proceso_por_familia']:.2f}\$",
    "family_sensitivity")
add("p familia PSO", rf"p=0\.{round(FAM['PSO']['familia_6v24']['p'], 3)*1000:03.0f}",
    "family_sensitivity")
add("p familia CMA-ES", rf"CMA-ES\s+contrast\s+from\s+\$\d\.\d+\$\s+to\s+\${FAM['CMA-ES']['familia_6v24']['p']:.2f}\$",
    "family_sensitivity")
add("diff familia", rf"mean\s+difference\s+\${FAM['PSO']['familia_6v24']['diff']:.2f}\$",
    "family_sensitivity")

# --- FLASH en dispersion ------------------------------------------------------
FLD = json.loads((V3 / "flash_dispersion.json").read_text())
_dr = [FLD["ratio"]] + [DISP[f]["ratio"] for f in ("STHE", "COLUMN", "REACTOR", "BATCH")]
add("dispersion de variantes, cinco familias", rf"\(\${min(_dr):.2f}\$ to \${max(_dr):.2f}\$\)",
    "flash_dispersion + dispersion_all")
add("dispersion de variantes HEN", rf"HEN\s+does\s+not\s+\(\${DISP['HEN']['ratio']:.2f}\$\)", "dispersion_all")

# --- SA / Nelder-Mead ---------------------------------------------------------
add("SA diff", rf"detectable\s+shift\s+\(\$\-{abs(a1['SA']['diff_cluster_means']):.3f}\$",
    "stats_v3.a1.SA")
add("NM diff", rf"\-{abs(a1['NelderMead']['diff_cluster_means']):.3f}",
    "stats_v3.a1.NelderMead")
add("NM p", rf"{a1['NelderMead']['welch']['p']:.3f}", "stats_v3.a1.NelderMead")

# --- 16x: head-to-head con su test -------------------------------------------
from scipy.stats import binomtest as _bt
_l16 = B1["level_16"]
_iw = _l16["n_untied"] - _l16["h2h_pso_wins"]
add("16x h2h", rf"{_iw} of {_l16['n_untied']} untied", "b1.level_16")
add("16x sign p", rf"{_bt(_iw, _l16['n_untied'], 0.5).pvalue:.2f}", "b1.level_16 (derivado)")

# --- clean points 5H5C -------------------------------------------------------
_h5 = _dom[_dom.instance == "HEN_5H5C"]
_h5 = _h5[_h5.budget == _h5.budget.max()]
_ncl = int(round((_h5.clean_rate * _h5.budget).sum()))
_ntot = int(_h5.budget.sum())
add("5H5C clean pts", rf"\${_ncl}\$ (?:of|in|clean points in) \${_ntot // 1000}\{{,\}}{_ntot % 1000:03d}\$",
    "portfolio_domain (derivado)")

# --- 9.7 desde el barrido de lambda ------------------------------------------
LAM = json.loads((R / "lambda_sweep_summary.json").read_text())
_rmin = min(x["ratio"] for x in LAM["per_instance"])
add("lambda min", rf"\${_rmin:.1f}\$", "lambda_sweep_summary")

# --- v4 (2026-09-30): cifras añadidas en la revisión para SWEVO --------------
# IC de Welch del contraste confirmatorio PSO y p ajustados por Holm sobre las
# siete pruebas por optimizador; se calculan aquí desde stats_v3.json para que
# "every statistic ... is computed by a released script" siga siendo cierto.
from scipy.stats import t as _t
_w = a1["PSO"]["welch"]
_se = _w["diff"] / _w["t"]
_tc = _t.ppf(0.975, _w["df"])
add("PSO Welch CI", rf"\[{_w['diff'] - _tc * _se:.2f}, {_w['diff'] + _tc * _se:.2f}\]",
    "stats_v3.a1.PSO.welch (derivado)")
_ps = sorted(((k, v["welch"]["p"]) for k, v in a1.items() if "welch" in v),
             key=lambda kv: kv[1])
_holm, _run = {}, 0.0
for _i, (_k, _p) in enumerate(_ps):
    _run = max(_run, min(1.0, (len(_ps) - _i) * _p))
    _holm[_k] = _run
add("Holm PSO", rf"adjusted\s+\$p={_holm['PSO']:.3f}\$", "stats_v3.a1 (Holm, derivado)")
add("Holm DE, CMA-ES y GA",
    rf"DE\s+rose\s+\([^)]*adjusted\s+\$p={_holm['DE']:.3f}\$\),\s+CMA-ES\s+fell\s+\([^)]*adjusted\s+\$p={_holm['CMA-ES']:.2f}\$\)",
    "stats_v3.a1 (Holm, derivado)")
add("Holm GA", rf"GA\s+fell\s+\([^)]*adjusted\s+\$p={_holm['GA']:.3f}\$\)", "stats_v3.a1 (Holm, derivado)")
add("B1 sign p 1x (2 dec)", rf"\$p={B1['level_1']['p_sign']:.2f}\$", "b1.level_1.p_sign")
add("B1 sign p 1x Bonferroni", rf"\$p={B1['level_1']['p_bonf3']:.2f}\$ after Bonferroni",
    "b1.level_1.p_bonf3")


# --- v5 (2026-10-30): analisis de sensibilidad de la revision ----------------
X = json.loads((V3 / "sensitivity_extras.json").read_text())
XR = X["readings"]
TT = json.loads((V3 / "sens_tie_tolerance.json").read_text())["readings"]
PB = json.loads((V3 / "pso_boundary.json").read_text())
CN = json.loads((V3 / "cmaes_normalized.json").read_text())
HF = json.loads((V3 / "hen_fixed_charge.json").read_text())
HS = HF["suite_reading"]


def _p2(v: float) -> str:
    """p con dos cifras como en el texto: 0.016, 0.11, 0.046."""
    return f"{v:.3f}" if v < 0.095 else f"{v:.2f}"


# post-hoc de Friedman
_mr = _A2["i_friedman_posthoc"]["mean_ranks"]
add("rango medio CMA-ES", rf"\${_mr['CMA-ES']:.2f}\$ for CMA-ES", "a2_posthoc.i")
add("rango medio PSO y DE",
    rf"\${_mr['PSO']:.2f}\$\s+for\s+PSO\s+and\s+\${_mr['DE']:.2f}\$\s+for\s+DE,\s+adjusted\s+\$p=1\.00\$",
    "a2_posthoc.i")
assert _mr["CMA-ES"] < _mr["PSO"] < _mr["DE"], _mr
# empates practicos
for _k, _lbl in (("tol_1e-03_primary", "1e-3"), ("tol_1e-02_primary", "1e-2")):
    add(f"empates {_lbl} PSO p", _sci(TT[_k]["welch_process_minus_bbob"]["PSO"]["p"]),
        f"sens_tie_tolerance.{_k}")
    add(f"empates {_lbl} CMA-ES share", rf"\\SI\{{{pct(TT[_k]['share_process']['CMA-ES'])}\}}",
        f"sens_tie_tolerance.{_k}")
_ch = TT["tol_1e-03_primary"]["winner_set_changes_vs_ref"]["process"]
add("empates 1e-3 n instancias", rf"\$10\^\{{-3\}}\$,\s+{_ch['n_changed'] if 'n_changed' in _ch else _ch['n']}\s+process\s+instances\s+gained\s+ties",
    "sens_tie_tolerance.tol_1e-03_primary")
_pci = TT["tol_1e-03_primary"]["process_changed_instances"]
add("empates 1e-3 CMA-ES unico ganador",
    rf"sole\s+winner\s+of\s+{sum(v['ref'] == ['CMA-ES'] for v in _pci.values())}\s+of\s+the\s+{len(_pci)}",
    "sens_tie_tolerance.tol_1e-03_primary.process_changed_instances")
_col = [k for k in _pci if k.startswith("COL")]
_bat = [k for k in _pci if k.startswith("BATCH")]
add("empates 1e-3 COLUMN y BATCH",
    rf"{len(_col)}\s+COLUMN\s+and\s+{len(_bat)}\s+BATCH\s+instances\s+among\s+them",
    "sens_tie_tolerance.tol_1e-03_primary.process_changed_instances")
# PSO con reflexion
_rf = XR["pso_reflect"]
add("reflect share PSO", rf"\\SI\{{{pct(_rf['share_process']['PSO'])}\}}\{{\\percent\}} of process instances",
    "sensitivity_extras.pso_reflect")
add("reflect share CMA-ES", rf"\\SI\{{{pct(_rf['share_process']['CMA-ES'])}\}}",
    "sensitivity_extras.pso_reflect")
add("reflect BBOB share", rf"\\SI\{{{pct(XR['pso_reflect_both']['share_bbob']['PSO'])}\}}",
    "sensitivity_extras.pso_reflect_both")
_w = _rf["welch"]["PSO"]
add("reflect diff", rf"difference \${_w['diff']:.3f}\$", "sensitivity_extras.pso_reflect")
add("reflect IC", rf"\[{_w['ci95'][0]:.2f}, {_w['ci95'][1]:.2f}\]", "sensitivity_extras.pso_reflect")
add("reflect Welch p", rf"Welch\s+\$p={_p2(_w['p'])}\$", "sensitivity_extras.pso_reflect")
add("reflect Holm", rf"adjusted\s+\$p={_p2(_w['p_holm7'])}\$", "sensitivity_extras.pso_reflect")
add("reflect familia", rf"family \(\$p={_p2(_rf['welch_family_unit']['PSO']['p'])}\$\)",
    "sensitivity_extras.pso_reflect")
_sb = X["seed_bootstrap_share_process"]
_ci = _sb["pso_reflect"]["PSO"]["ci95"]
add("reflect bootstrap", rf"\\SI\{{{100*_ci[0]:.0f}\}}\{{\\percent\}} to \\SI\{{{100*_ci[1]:.0f}\}}",
    "sensitivity_extras.seed_bootstrap")
_pa = PB["part_a"]["frac_bound_by_optimizer_all19"]
add("PSO best en cota", rf"on\s+average\s+\\SI\{{{pct(_pa['PSO'])}\}}\{{\\percent\}}\s+of\s+the\s+coordinates\s+of\s+PSO's\s+best\s+point",
    "pso_boundary.part_a")
add("CMA-ES best en cota", rf"\(\\SI\{{{pct(_pa['CMA-ES'])}\}}", "pso_boundary.part_a")
_l3 = X["boundary"]["best_point_frac_1e-3_by_family"]["CMA-ES"]
assert min(_l3.values()) == 0.0, "el texto dice 'none' para el minimo por familia"
_fmin, _fmax = min(_l3, key=_l3.get), max(_l3, key=_l3.get)
add("CMA-ES 1e-3 por familia",
    rf"from\s+none\s+in\s+{_fmin}\s+to\s+\\SI\{{{100*_l3[_fmax]:.0f}\}}\{{\\percent\}}\s+in\s+{_fmax}",
    "sensitivity_extras.boundary")
_bkc = X['boundary']['best_known_by_finder']['CMA-ES']
add("mejor conocido CMA-ES 1e-3",
    rf"have\s+{_bkc['n_coords_within_1e-3']}\s+of\s+their\s+{_bkc['n_coords']}\s+coordinates",
    "sensitivity_extras.boundary")
_pc = PB["part_b"]["process_only_paired"]["per_cluster"]
add("reflect HEN 5 y 6 de 9",
    rf"won\s+{round(9*_pc['HEN_3H3C']['reflect'])}\s+of\s+the\s+9\s+instances\s+of\s+the\s+first\s+network\s+and\s+"
    rf"{round(9*_pc['HEN_5H5C']['reflect'])}\s+of\s+the\s+9\s+of\s+the\s+second",
    "pso_boundary.part_b.process_only_paired")
# CMA-ES escalado
_nm, _sd = XR["cmaes_norm"], XR["cmaes_stds"]
add("norm share CMA-ES", rf"raised\s+it\s+to\s+\\SI\{{{pct(_nm['share_process']['CMA-ES'])}\}}", "sensitivity_extras.cmaes_norm")
add("stds share CMA-ES", rf"\\SI\{{{pct(_sd['share_process']['CMA-ES'])}\}}", "sensitivity_extras.cmaes_stds")
add("norm PSO p", _sci(_nm["welch"]["PSO"]["p"]), "sensitivity_extras.cmaes_norm")
add("norm Holm", rf"Holm-adjusted\s+\$p={_p2(_nm['welch']['PSO']['p_holm7'])}\$", "sensitivity_extras.cmaes_norm")
add("norm familia", rf"\$p={_p2(_nm['welch_family_unit']['PSO']['p'])}\$\s+with\s+families",
    "sensitivity_extras.cmaes_norm")
add("norm CMA-ES diff", rf"\$-{abs(_nm['welch']['CMA-ES']['diff']):.3f}\$ \(\$p={_nm['welch']['CMA-ES']['p']:.2f}\$\)",
    "sensitivity_extras.cmaes_norm")
_ci = _sb["cmaes_norm"]["CMA-ES"]["ci95"]
add("norm bootstrap", rf"\\SI\{{{100*_ci[0]:.0f}\}}\{{\\percent\}}\s+to\s+\\SI\{{{100*_ci[1]:.0f}\}}",
    "sensitivity_extras.seed_bootstrap")
_pf = CN["per_family"]
for _f in ("STHE",):
    add(f"norm {_f}", rf"\\SI\{{{pct(_pf[_f]['win_share_cmaes']['stored'])}\}}\{{\\percent\}}\s+to\s+"
        rf"\\SI\{{{pct(_pf[_f]['win_share_cmaes']['norm'])}\}}", "cmaes_normalized.per_family")
_nb = XR["cmaes_norm_both"]
add("norm BBOB share", rf"\\SI\{{{pct(_nb['share_bbob']['CMA-ES'])}\}}\{{\\percent\}},\s+the\s+same\s+rounded\s+value",
    "sensitivity_extras.cmaes_norm_both")
_jb = XR["joint_both"]
# el texto dice que la cuota BBOB reescalada coincide, redondeada, con la de proceso
assert pct(_nb["share_bbob"]["CMA-ES"]) == pct(XR["cmaes_norm"]["share_process"]["CMA-ES"])
add("lectura conjunta en el resumen",
    rf"to\s+{pct(_jb['share_process']['CMA-ES'])}\\%\s+when\s+PSO\s+also\s+reflected\s+at\s+the\s+bounds",
    "sensitivity_extras.joint_both")
add("norm both CMA-ES diff", rf"\$-{abs(_nb['welch']['CMA-ES']['diff']):.3f}\$\s+\(\$p={_nb['welch']['CMA-ES']['p']:.2f}\$\)",
    "sensitivity_extras.cmaes_norm_both")
add("cambio maximo en BBOB", rf"optimizer\s+varied\s+by\s+at\s+most\s+{100*X['max_abs_bbob_share_shift']:.2f}\s+points",
    "sensitivity_extras.max_abs_bbob_share_shift")
# 2026-11-21 (M4): el resumen ya no da la cuota de PSO con reflexion; sigue verificada en 4.2 y en Conclusiones.
# tau en todas las lecturas (sin random)
_taus = [r["tau_no_random"] for r in XR.values()] + [r["tau"]["no_random"] for r in TT.values()]
add("tau minimo lecturas", r"between\s+" + re.escape(f"${min(_taus):+.2f}$") + r"\s+and\s+"
    + re.escape(f"${max(_taus):+.2f}$"),
    "sensitivity_extras + sens_tie_tolerance")
_ups = {k: round(r["tau_ci95_no_random_fresh_rng"][1], 2) for k, r in XR.items()}
_ups.update({k: round(r["tau"]["ci95_no_random_fresh_rng"][1], 2) for k, r in TT.items()})
_alt_k = ("tol_1e-03_alt_bbob_1e-9", "tol_1e-03_additional_coco_target")
_up_main = {v for k, v in _ups.items() if k not in _alt_k}
_up_alt = {_ups[k] for k in _alt_k}
assert len(_up_main) == 1 and len(_up_alt) == 1, _ups
_up0, _up1 = next(iter(_up_main)), next(iter(_up_alt))
_hs_up = json.loads((V3 / "hen_fixed_charge.json").read_text())["suite_reading"]["tau_ci95_no_random_fresh_rng"][1]
assert round(_hs_up, 2) < _up0 < _up1
add("tau IC superior por lectura", r"The\s+upper\s+end\s+of\s+its\s+bootstrap\s+interval\s+is\s+"
    + re.escape(f"${_up0:.2f}$") + r"\s+in\s+most\s+readings,\s+" + re.escape(f"${_up1:.2f}$")
    + r"\s+in\s+the\s+two\s+readings\s+at\s+a\s+\$10\^\{-3\}\$\s+tolerance\s+with\s+the\s+alternative\s+BBOB\s+tie\s+rules\s+\(supplementary\s+material\),"
    r"\s+and\s+" + re.escape(f"${_hs_up:.2f}$") + r"\s+with\s+the\s+saturating\s+network\s+encoding",
    "sensitivity_extras + sens_tie_tolerance + hen")
# geometria
add("razon de anchos", rf"factor of \${X['process_geometry']['width_ratio_max_min_overall']:.0f}\$",
    "sensitivity_extras.process_geometry")
add("BBOB optimos interiores",
    rf"{X['bbob_optimum_location']['functions_with_xopt_in_[-4,4]']}\s+of\s+(?:the|its)\s+24\s+functions",
    "sensitivity_extras.bbob_optimum_location")
# reinicios
_rs = X["restarts"]
add("reinicios d=75", rf"in all {_rs['hen5_runs']} restart-variant runs", "sensitivity_extras.restarts")
add("reinicios d=27", rf"{_rs['hen3_l16']['seeds_with_restart_per_variant']['IPOP']}\s+of\s+the\s+30\s+seeds\s+restarted\s+once",
    "sensitivity_extras.restarts")
_hg = _rs["hen_gap_by_network"]
add("brecha d=75 1x->16x", rf"\${_hg['HEN_5H5C']['1']['IPOP']:.2f}\$ to \${_hg['HEN_5H5C']['16']['IPOP']:.2f}\$ at \$d=75\$",
    "sensitivity_extras.restarts")
add("casos con reinicio a 16x", rf"at\s+least\s+one\s+on\s+{len(_rs['l16_ipop_cases_median_ge1'])}\s+of\s+the\s+19\s+base\s+cases",
    "sensitivity_extras.restarts")
_pp = _rs["ipop_bipop_pairs"]
add("pares IPOP/BIPOP", rf"{_pp['small_run']}\s+of\s+the\s+{_pp['n']}\s+instrumented", "sensitivity_extras.restarts")
# lideres
_bc = X["leadership"]["base_case_median_gap"]
_h = ("HEN_2H2C", "HEN_3H3C", "HEN_5H5C")
def _s2(v: float) -> str:
    """Dos cifras significativas, como en la tabla del SI (make_si_sensitivity_tables.num)."""
    import math
    return f"{v:.{max(1 - int(math.floor(math.log10(abs(v)))), 0)}f}"


add("rango HEN CMA-ES", rf"\${_s2(min(_bc['CMA-ES'][c] for c in _h))}\$\s+to\s+\${_s2(max(_bc['CMA-ES'][c] for c in _h))}\$\s+for\s+CMA-ES",
    "sensitivity_extras.leadership")
add("rango HEN PSO", rf"\${_s2(min(_bc['PSO'][c] for c in _h))}\$\s+to\s+\${_s2(max(_bc['PSO'][c] for c in _h))}\$\s+for\s+PSO",
    "sensitivity_extras.leadership")


# --- v6 (2026-10-30, tras la auditoria adversarial) ---------------------------
_rb = XR["pso_reflect_both"]
_sp = X["boundary"]["spearman_bound_frac_vs_gap"]
add("Spearman 1e-9", rf"\\rho={_sp['additional_tol_1e-9']['rho']:.2f}\$,\s+\$p={_sp['additional_tol_1e-9']['p']:.3f}\$",
    "sensitivity_extras.boundary.spearman")
add("Spearman 1e-3", rf"\\rho={_sp['additional_tol_1e-3']['rho']:.2f}\$,\s+\$p=" + _sci(_sp['additional_tol_1e-3']['p']),
    "sensitivity_extras.boundary.spearman")
_wxp = [r["wilcoxon_gap_pso_cmaes_base"]["p"] for r in XR.values()]
_wxp.append(HS["wilcoxon_gap_pso_cmaes_base"]["p"])
add("rango Wilcoxon lecturas", rf"\$p\$\s+from\s+\${min(_wxp):.3f}\$\s+to\s+\${max(_wxp):.3f}\$",
    "sensitivity_extras.readings.*.wilcoxon_gap_pso_cmaes_base")
assert len(EFF["pso_vs_cmaes_gap"]) == len(_wxp)
_rr = [x["r"] for x in EFF["pso_vs_cmaes_gap"].values()]
add("rango de r en los analisis", rf"\$r\$\s+from\s+\${min(_rr):.2f}\$\s+to\s+\${max(_rr):.2f}\$", "effect_sizes.pso_vs_cmaes_gap")
_pp = [r["welch"]["PSO"]["p"] for r in XR.values() if r is not XR["pso_reflect_both"] and r is not XR.get("cmaes_norm_both")]
_pp += [TT[k]["welch_process_minus_bbob"]["PSO"]["p"] for k in ("tol_1e-03_primary", "tol_1e-02_primary")]
_pp += [XR[k]["welch"]["PSO"]["p"] for k in ("pso_reflect_both", "cmaes_norm_both")]
_pp += [HS["welch_pso"]["p"]]
add("rango p PSO lecturas", rf"ranges\s+from\s+\${_sci(min(_pp))}\$\s+to\s+\${max(_pp):.3f}\$",
    "sensitivity_extras + sens_tie_tolerance + hen_fixed_charge")
_sh = X["share_shift_by_variant"]
add("cambio proceso PSO", rf"PSO's\s+process\s+share\s+by\s+{100*abs(_sh['PSO reflect']['process']):.1f}\s+points",
    "sensitivity_extras.share_shift_by_variant")
add("cambio proceso CMA-ES", rf"CMA-ES\s+by\s+{100*abs(_sh['CMA-ES unit scale']['process']):.1f}\s+points",
    "sensitivity_extras.share_shift_by_variant")
add("Holm reflect en Results", rf"\(adjusted\s+\$p={_p2(_rf['welch']['PSO']['p_holm7'])}\$\)\s+or\s+the\s+grouping\s+by\s+family",
    "sensitivity_extras.pso_reflect")
_g = PB["part_b"]["per_base_case_gap"]["per_case"]
add("HEN reflect brecha d=27", rf"\${_g['HEN_3H3C']['median_gap_to_bk_pso']:.2f}\$\s+to\s+\${_g['HEN_3H3C']['median_gap_to_bk_reflect']:.2f}\$\s+at\s+\$d=27\$",
    "pso_boundary.part_b.per_base_case_gap")
add("HEN reflect brecha d=75", rf"\${_g['HEN_5H5C']['median_gap_to_bk_pso']:.2f}\$\s+to\s+\${_g['HEN_5H5C']['median_gap_to_bk_reflect']:.2f}\$\s+at\s+\$d=75\$",
    "pso_boundary.part_b.per_base_case_gap")


_hg1 = X["restarts"]["hen_gap_by_network"]
add("CMA-ES minimo HEN 1x",
    rf"at\s+least\s+\${min(_hg1['HEN_3H3C']['1'][o] for o in ('CMA-ES', 'IPOP', 'BIPOP')):.2f}\$\s+and\s+\${min(_hg1['HEN_5H5C']['1'][o] for o in ('CMA-ES', 'IPOP', 'BIPOP')):.2f}\$",
    "sensitivity_extras.restarts.hen_gap_by_network")

# --- suite de 164 instancias: encuadre, sensibilidad y figuras -----------------
def lit(text: str) -> str:
    """Texto literal de LaTeX -> regex; cada espacio vale cualquier blanco."""
    return re.escape(text).replace(r"\ ", r"\s+")


def addl(label: str, text: str, source: str) -> None:
    add(label, lit(text), source)


def add_si(label: str, pattern: str, source: str) -> None:
    checks_si.append((label, pattern, source))


def addl_si(label: str, text: str, source: str) -> None:
    add_si(label, lit(text), source)


def si(x: float, dec: int = 1) -> str:
    return rf"\SI{{{100 * x:.{dec}f}}}{{\percent}}"


BD = json.loads((V3 / "best_designs.json").read_text())
AT = json.loads((V3 / "attainability.json").read_text())
NN = json.loads((V3 / "b3_nn_lists.json").read_text())
TR = json.loads((V3 / "tie_rule_sensitivity.json").read_text())
SRK = json.loads((V3 / "seed_regression_recheck.json").read_text())
SRG = json.loads((V3 / "seed_regression.json").read_text())
_st, _jn, _jb = XR["stored"], XR["joint"], XR["joint_both"]
_mrs, _mrj = _st["mean_rank"], _jb["mean_rank"]

# abstract y resultados principales
addl("abstract CMA-ES", rf"won {pct(a1['CMA-ES']['bbob_frac'])}\% of BBOB and "
     rf"{pct(a1['CMA-ES']['proc_frac'])}\% of the process", "stats_v3.a1")
# 2026-11-21 (M4): resumen en palabras; las tau salen del resumen (siguen en 4.1 y 4.2).
# 2026-11-24: el resumen ya no da las cuotas de PSO; siguen verificadas en 4.1.
add("abstract p y Holm", r"gave\s+\$p=" + _sci(a1["PSO"]["welch"]["p"]) + lit(r"$ (Holm-adjusted $")
    + f"{_holm['PSO']:.3f}" + lit(r"$)"), "stats_v3.a1")
_bd = pd_ = None
import pandas as _pd2
_bl = _pd2.read_csv(R / "baselines.csv", usecols=["instance", "d", "budget"]).drop_duplicates("instance")
_epv = _bl.budget / _bl.d
addl("presupuesto por variable", f"{round(_epv.min())} to {round(_epv.max())} evaluations per variable",
     "baselines.csv (derivado)")
addl("cuotas DE y PSO en proceso", rf"DE {si(a1['DE']['proc_frac'])} and PSO {si(a1['PSO']['proc_frac'])}",
     "stats_v3.a1")
addl("cuotas DE y PSO en BBOB", rf"won {si(a1['DE']['bbob_frac'])} and {si(a1['PSO']['bbob_frac'])} of the "
     "BBOB instances", "stats_v3.a1")
addl("tau IC cuotas", rf"is $[{tau['ci95_no_random'][0]:.2f}, {tau['ci95_no_random'][1]:.2f}]$",
     "stats_v3.a2_tau")
addl("tau regla de empates", rf"yields $\tau={TR['tau_no_random']:+.2f}$", "tie_rule_sensitivity")
addl("empates totales", f"the {S['ties']['process'] + S['ties']['bbob']} median ties", "stats_v3.ties")
addl("tau rangos medios", rf"$\tau={_mrs['tau_no_random']:+.2f}$ (interval "
     rf"$[{_mrs['tau_ci95_cluster_bootstrap'][0]:.2f}, {_mrs['tau_ci95_cluster_bootstrap'][1]:.2f}]$), "
     rf"with {_mrs['n_concordant']} of the {_mrs['n_pairs']} pairs concordant", "sensitivity_extras.stored.mean_rank")
assert all(("PSO" in d_) or ("DE" in d_) for d_ in _mrs["discordant_pairs"]) and _mrs["n_discordant"] == 3
addl("rangos medios BBOB", rf"mean rank of ${_mrs['mean_rank_bbob']['CMA-ES']:.2f}$, ahead of GA at "
     rf"${_mrs['mean_rank_bbob']['GA']:.2f}$", "sensitivity_extras.stored.mean_rank")
addl("rangos medios proceso", rf"CMA-ES, PSO and DE have mean ranks of "
     rf"${_mrs['mean_rank_process']['CMA-ES']:.2f}$, ${_mrs['mean_rank_process']['PSO']:.2f}$ and "
     rf"${_mrs['mean_rank_process']['DE']:.2f}$",
     "sensitivity_extras.stored.mean_rank")
_fgx = S["a2_family_gaps"]
addl("NM frente a azar", rf"(${_fgx['NelderMead']['HEN']:.2f}$ and ${_fgx['NelderMead']['STHE']:.2f}$) "
     rf"exceeded that of random search (${_fgx['random']['HEN']:.2f}$ and ${_fgx['random']['STHE']:.2f}$",
     "stats_v3.a2_family_gaps")
_pl = X["leadership"]["point_leader"]
assert _pl == {"BATCH": "CMA-ES", "COLUMN": "CMA-ES", "FLASH": "DE", "HEN": "PSO",
               "REACTOR": "CMA-ES", "STHE": "DE"}, _pl
addl("lideres por familia", "CMA-ES leads BATCH, COLUMN and REACTOR, DE leads FLASH and STHE, and PSO "
     "leads HEN", "sensitivity_extras.leadership.point_leader")
_bl_ = X["leadership"]["base_case_leader"]
_cnt = {o: sorted(c for c, w in _bl_.items() if w == o) for o in set(_bl_.values())}
assert (len(_cnt["CMA-ES"]), len(_cnt["DE"]), len(_cnt["PSO"]), _cnt["SA"]) == (9, 6, 3, ["HEN_2H2C"]), _cnt
assert _cnt["DE"] == ["FLASH_S2", "FLASH_S3", "FLASH_S4", "STHE_CASE1", "STHE_CASE3", "STHE_CASE4"], _cnt
assert _cnt["PSO"] == ["HEN_3H3C", "HEN_5H5C", "STHE_CASE2"], _cnt
addl("lideres por caso base", "FLASH cases and three STHE cases. PSO has it on two HEN cases and one STHE case",
     "sensitivity_extras.leadership.base_case_leader")
assert _fgx["CMA-ES"]["COLUMN"] < 1e-4
addl("brecha COLUMN", rf"below $10^{{-4}}$ and that of PSO is ${_fgx['PSO']['COLUMN']:.3f}$",
     "stats_v3.a2_family_gaps")
_rw = X["runs_without_evaluable_point"]
addl("corridas sin punto evaluable", rf"In {_rw['n_runs']} of the ${_rw['n_total'] // 1000}{{,}}{_rw['n_total'] % 1000:03d}$ "
     "process runs", "sensitivity_extras.runs_without_evaluable_point")
assert _rw["by_family"] == {"COLUMN": _rw["n_runs"]}, _rw["by_family"]
addl("corridas sin punto evaluable, reparto", f"{_rw['by_optimizer']['CMA-ES']} runs of CMA-ES and "
     f"{_rw['by_optimizer']['NelderMead']} of Nelder-Mead, all of them on distillation instances",
     "sensitivity_extras.runs_without_evaluable_point")
assert len(_rw["instances_all_seeds_failed"]) == 1 and _rw["instances_all_seeds_failed"][0].endswith("|CMA-ES")

# metodos
addl("variantes descartadas", f"Seven of the {19 * 8} candidate variants were discarded", "derivado")
assert 19 * 8 - (S["n_proc"] - 19) == 7
addl("variantes en la suite", f"Of the {S['n_proc']} instances, {S['n_proc'] - 19} are parametric variants",
     "stats_v3.n_proc")
addl("A3 desplazamiento", rf"by at most ${S['a3']['max_shift_pp']:.2f}$ percentage points", "stats_v3.a3")
assert AT["summary"]["n_with_witness"] == S["n_proc"] and AT["summary"]["pass"]
addl("testigos de alcanzabilidad", f"For each of the {S['n_proc']} instances the release includes a witness",
     "attainability")
_holm_txt = f"{_holm['PSO']:.3f}"
addl("Holm en Results", rf"gave an adjusted $p={_holm_txt}$", "stats_v3.a1 (Holm)")

# sensibilidad
# 2026-11-21: el conteo a 10 % paso al parrafo de perfiles (bloque de run_performance_profiles.py).
_t2 = TT["tol_1e-02_primary"]
assert max(_t2["share_process"], key=_t2["share_process"].get) == "DE"
assert 0 < _t2["share_process"]["DE"] - _t2["share_process"]["CMA-ES"] < 0.01
addl("empates 1e-2 DE", rf"just below that of DE ({si(_t2['share_process']['DE'])})", "sens_tie_tolerance")
assert round(TT["tol_1e-03_primary"]["tau"]["no_random"], 2) == round(_t2["tau"]["no_random"], 2)
addl("empates tau", rf"is ${_t2['tau']['no_random']:+.2f}$ at both tolerances", "sens_tie_tolerance")
addl("reflect cuotas CMA-ES y DE", rf"CMA-ES {si(_rf['share_process']['CMA-ES'])} and DE "
     rf"{si(_rf['share_process']['DE'])}", "sensitivity_extras.pso_reflect")
_hw, _hb = X["boundary"]["holm_significant_reflect_worse"], X["boundary"]["holm_significant_reflect_better"]
assert sorted(_hw) == ["HEN_2H2C", "HEN_3H3C", "HEN_5H5C"], _hw
assert sorted(_hb) == ["BATCH_P20", "BATCH_P5", "COL_HIGHPURITY"], _hb
assert all(_g[c]["seeds_reflect_worse"] == 30 for c in ("HEN_3H3C", "HEN_5H5C"))
assert not CN["primary_verdict"]["C1_pass"] and not CN["primary_verdict"]["C2_pass"]
addl("conjunta cuotas proceso", rf"CMA-ES won {si(_jb['share_process']['CMA-ES'])} of process instances, DE "
     rf"{si(_jb['share_process']['DE'])} and PSO {si(_jb['share_process']['PSO'])}",
     "sensitivity_extras.joint_both")
addl("conjunta cuotas BBOB", rf"were {si(_jb['share_bbob']['CMA-ES'])}, {si(_jb['share_bbob']['DE'])} and "
     rf"{si(_jb['share_bbob']['PSO'])}", "sensitivity_extras.joint_both")
assert _jb["welch"]["PSO"]["diff"] > 0 and abs(_jb["welch"]["CMA-ES"]["diff"]) < 0.05
addl("conjunta contrastes", rf"was then ${_jb['welch']['CMA-ES']['diff']:+.3f}$ "
     rf"($p={_jb['welch']['CMA-ES']['p']:.2f}$) and the PSO contrast $+{_jb['welch']['PSO']['diff']:.3f}$ "
     rf"($p={_jb['welch']['PSO']['p']:.3f}$)", "sensitivity_extras.joint_both")
addl("conjunta rangos medios", rf"were ${_mrj['mean_rank_process']['CMA-ES']:.2f}$ for CMA-ES, "
     rf"${_mrj['mean_rank_process']['PSO']:.2f}$ for PSO and ${_mrj['mean_rank_process']['DE']:.2f}$ for DE",
     "sensitivity_extras.joint_both")
assert _mrj["mean_rank_process"]["CMA-ES"] < _mrj["mean_rank_process"]["PSO"] < _mrj["mean_rank_process"]["DE"]
addl("conjunta tau rangos", rf"rose to ${_mrj['tau_no_random']:+.2f}$ (interval "
     rf"$[{_mrj['tau_ci95_cluster_bootstrap'][0]:.2f}, {_mrj['tau_ci95_cluster_bootstrap'][1]:.2f}]$)",
     "sensitivity_extras.joint_both")
addl("conjunta tau cuotas", rf"shares was ${_jb['tau_no_random']:+.2f}$", "sensitivity_extras.joint_both")
_wj = _jb["wilcoxon_gap_pso_cmaes_base"]
addl("conjunta casos base", f"on {_wj['n_cmaes_lower_gap']} of 19", "sensitivity_extras.joint_both")
addl("conjunta Wilcoxon", rf"separate the two ($p={_wj['p']:.3f}$, $r={EFF['pso_vs_cmaes_gap']['joint_both']['r']:.2f}$)",
     "sensitivity_extras.joint_both + effect_sizes")
_allr = list(XR.values())
_de_p = [r["share_process"]["DE"] for r in _allr] + [TT[k]["share_process"]["DE"] for k in TT] \
    + [HS["share_process"]["DE"]]
_de_b = [r["share_bbob"]["DE"] for r in _allr] + [TT[k]["share_bbob"]["DE"] for k in TT]
_ga_p = [r["share_process"]["GA"] for r in _allr] + [TT[k]["share_process"]["GA"] for k in TT] \
    + [HS["share_process"]["GA"]]
_ga_b = [r["share_bbob"]["GA"] for r in _allr] + [TT[k]["share_bbob"]["GA"] for k in TT]
addl("DE en todas las lecturas", rf"between {si(min(_de_p), 0)} and {si(max(_de_p), 0)} of the process "
     rf"instances, compared with at most {si(max(_de_b))}", "sensitivity_extras + sens_tie_tolerance + hen")
addl("DE en Discussion", rf"at least {si(min(_de_p), 0)} against at most {si(max(_de_b))}", "idem")
addl("GA en Discussion", rf"with at least {si(min(_ga_b))}, won at most {si(max(_ga_p))}", "idem")
import math as _math
assert _math.floor(100 * min(_de_p)) == 16
for _r in list(XR.values()) + list(TT.values()):
    assert sorted(_r["share_bbob"], key=_r["share_bbob"].get, reverse=True)[1] == "GA"
# 2026-11-24: el resumen dice que ningun contraste pasa Holm en ninguna configuracion
# (bloque de run_win_concentration.py) en lugar de las cotas de DE y GA.
_tau_all = [r["tau_no_random"] for r in XR.values()] + [r["tau"]["no_random"] for r in TT.values()] + [HS["tau_no_random"]]
assert max(_tau_all) < 0.6
addl("tau del resumen: rango entre analisis", "The rank correlation of win shares between the suites "
     rf"ranged from ${min(_tau_all):+.2f}$ to ${max(_tau_all):+.2f}$",
     "sensitivity_extras + sens_tie_tolerance + hen (min y max de tau sobre cuotas)")

_mrt = [r["mean_rank"]["tau_no_random"] for r in _allr] + [HS["mean_rank"]["tau_no_random"]]
addl("tau rangos medios en todas las lecturas", rf"from ${min(_mrt):+.2f}$ to ${max(_mrt):+.2f}$",
     "sensitivity_extras.readings.*.mean_rank")
_sj = X["share_shift_joint"]
addl("cambio conjunto", f"raised the CMA-ES share by {100 * _sj['CMA-ES']['process']:.1f} points and lowered "
     f"that of PSO by {100 * abs(_sj['PSO']['process']):.1f}", "sensitivity_extras.share_shift_joint")
assert abs(100 * X["max_abs_bbob_share_shift_incl_joint"] - 1.25) < 0.005
addl("hasta 19 puntos", f"by up to {round(100 * _sj['CMA-ES']['process'])} points",
     "sensitivity_extras.share_shift_joint")
_bf = BD["by_family"]
_tc = sum(v["n_coords"] for v in _bf.values()); _tn = sum(v["n_near_bound"] for v in _bf.values())
addl("coordenadas en cota, total", f"Of the {_tc} coordinates of the 19 best-known points, {_tn} lie within",
     "best_designs.by_family")
assert _bf["COLUMN"]["n_near_bound"] == 0
addl("coordenadas en cota, por familia",
     f"{_bf['HEN']['n_near_bound']} of {_bf['HEN']['n_coords']} in the networks, "
     f"{_bf['REACTOR']['n_near_bound']} of {_bf['REACTOR']['n_coords']} in the reactor trains, "
     f"{_bf['STHE']['n_near_bound']} of {_bf['STHE']['n_coords']} in the exchangers, "
     f"{_bf['FLASH']['n_near_bound']} of {_bf['FLASH']['n_coords']} in the flash cascades, "
     f"{_bf['BATCH']['n_near_bound']} of {_bf['BATCH']['n_coords']} in the batch cases and none of "
     f"{_bf['COLUMN']['n_coords']}", "best_designs.by_family")

# mecanismo de las redes
_c5, _c3 = HF["cells"]["5H5C|stored"], HF["cells"]["3H3C|stored"]
addl("HEN fracciones exactas", rf"{si(_c5['mean_frac_exact_zero']['PSO'])} of the coordinates were exactly zero "
     rf"and {si(_c5['mean_frac_exact_one']['PSO'])} exactly one", "hen_fixed_charge.cells")
assert all(_c5[k][o] < 0.01 for k in ("mean_frac_exact_zero", "mean_frac_exact_one")
           for o in ("CMA-ES", "DE", "PSO-reflect"))
_mu = _c5["median_units"]
addl("HEN unidades", f"a median of {_mu['PSO']:.0f} units in those best points, compared with {_mu['CMA-ES']:.0f} for "
     f"CMA-ES, {_mu['DE']:.0f} for DE and {_mu['PSO-reflect']:.0f} for PSO with reflection",
     "hen_fixed_charge.cells")
_k3, _k5, _k2 = HF["criteria"]["3H3C"], HF["criteria"]["5H5C"], HF["criteria"]["2H2C"]
addl("HEN sin cargo fijo", rf"fell from ${_k3['cmaes_excess_stored']:.2f}$ to ${_k3['cmaes_excess_cf0']:.3f}$ at "
     rf"$d=27$ and from ${_k5['cmaes_excess_stored']:.2f}$ to ${_k5['cmaes_excess_cf0']:.2f}$ at $d=75$",
     "hen_fixed_charge.criteria")
addl("HEN saturada", rf"fell to $-{abs(_k3['cmaes_excess_saturating']):.3f}$ and "
     rf"$-{abs(_k5['cmaes_excess_saturating']):.3f}$", "hen_fixed_charge.criteria")
addl("HEN reflexion saturada", rf"(excess $-{abs(_k3['reflect_excess_saturating']):.3f}$ and "
     rf"$-{abs(_k5['reflect_excess_saturating']):.3f}$)", "hen_fixed_charge.criteria")
addl("HEN K3", rf"to ${_k2['cmaes_excess_cf5500']:.3f}$, below the required $0.05$", "hen_fixed_charge.criteria")
assert all(HF["criteria"][c][k] for c in ("3H3C", "5H5C")
           for k in ("K1_fixed_charge_carries", "K2_exact_bound_carries_cmaes")) and not _k2["K3_reverse_direction"]
_m2 = HF["cells"]["2H2C|cf5500"]["median_best"]["PSO"]; _m2s = HF["cells"]["2H2C|stored"]["median_best"]["PSO"]
addl("HEN peso del cargo", rf"{si(5500.0 / _m2)} of the cost and the charge of the main runs is {si(100.0 / _m2s, 2)}",
     "hen_fixed_charge.cells (derivado; Cf de la1/vendor/case_studies.py)")
addl("HEN lectura de suite", rf"PSO then won {si(HS['hen_family_share']['PSO'])} of the network instances, "
     rf"compared with {si(HS['hen_family_share_stored']['PSO'])} in the main runs, and {si(HS['share_process']['PSO'])} of "
     rf"the process suite, with CMA-ES at {si(HS['share_process']['CMA-ES'])} and DE at "
     rf"{si(HS['share_process']['DE'])}", "hen_fixed_charge.suite_reading")
_hwp = HS["welch_pso"]
addl("HEN contraste de suite", rf"was then $+{_hwp['diff']:.3f}$ (95\% confidence interval "
     rf"$[{_hwp['ci95'][0]:.2f}, {_hwp['ci95'][1]:.2f}]$, $p={_hwp['p']:.3f}$; Holm-adjusted "
     rf"$p={_hwp['p_holm7']:.2f}$)", "hen_fixed_charge.suite_reading")
assert not HS["criterion"]["passes"]
_fs, _fr = _st["share_process_by_family"]["REACTOR"]["PSO"], _rf["share_process_by_family"]["REACTOR"]["PSO"]
addl("REACTOR con y sin reflexion", rf"PSO won {si(_fs, 0)} of the REACTOR instances with projection and "
     rf"{si(_fr, 0)} with reflection", "sensitivity_extras.share_process_by_family")

# espacio de instancias
_ex = NN["expanded_i1_i5"]["counts_by_family"]
_ill = ("f02", "f10", "f11", "f12")
addl("mapeo por clase", f"{sum(_ex['REACTOR'].get(f, 0) for f in _ill)} of the 27 REACTOR instances and "
     f"{sum(_ex['STHE'].get(f, 0) for f in _ill)} of the 31 STHE instances", "b3_nn_lists")
_rx = sorted(_ex["REACTOR"].items(), key=lambda kv: -kv[1])
assert sum(n for _, n in _rx) == 27
_rx_txt = [rf"\texttt{{{f}}} ({n} of 27 instances)" if i == 0 else rf"\texttt{{{f}}} ({n})"
           for i, (f, n) in enumerate(_rx)]
addl("vecinos REACTOR", ", ".join(_rx_txt[:-1]) + " and " + _rx_txt[-1], "b3_nn_lists")
addl("vecinos STHE", rf"\texttt{{f18}} ({_ex['STHE']['f18']} of 31), \texttt{{f12}} ({_ex['STHE']['f12']}), "
     rf"\texttt{{f10}} ({_ex['STHE']['f10']}) and \texttt{{f11}} ({_ex['STHE']['f11']})", "b3_nn_lists")
assert sum(_ex["STHE"].values()) == 31 and set(_ex["STHE"]) == {"f18", "f12", "f10", "f11"}
_alt = NN["additional_without_earlier_undefined_features"]
addl("mapeo con 19 features", rf"falling from {si(_alt['frozen']['top2']['STHE']['conc'], 0)} to "
     rf"{si(_alt['expanded']['top2']['STHE']['conc'], 0)}", "b3_nn_lists.additional")
assert not _alt["gate_pass_by_family"]["STHE"] and sum(_alt["gate_pass_by_family"].values()) == 5
assert GATE["gate_verdict"] == "FAIL: REACTOR", GATE["gate_verdict"]
_bb = NN["batch_by_base_case"]["expanded_i1_i5"]
assert all(max(v["counts"], key=v["counts"].get) == "f11" for v in _bb.values())
addl("BATCH por nivel", f"({_bb['BATCH_P5']['counts']['f11']}, {_bb['BATCH_P10']['counts']['f11']} and "
     f"{_bb['BATCH_P20']['counts']['f11']} of the 9", "b3_nn_lists.batch_by_base_case")
_hp = _d2[_d2.instance == "COL_HIGHPURITY"]
assert float(_hp.clean_rate.max()) == 0.0
_nhp = int(_hp.budget.sum())
_att = {x["instance"]: x for x in AT["instances"]}
assert _att["COL_HIGHPURITY"]["sobol_clean"] == 2
addl("COL_HIGHPURITY sin punto limpio", rf"no clean point among the ${_nhp // 1000}{{,}}{_nhp % 1000:03d}$ "
     rf"sampled, and two among the $4{{,}}096$ points", "portfolio_domain + attainability")
_dq = _pd.read_csv(R / "features" / "portfolio_domain.csv")
_dq = _dq[_dq.budget == _dq.groupby("instance").budget.transform("max")]
_cr = _dq.groupby("instance").cost_ratio_fail_over_ok.mean().dropna()
assert len(_cr) == 5
addl_si("razon de tiempos (SI)", rf"(${_cr.min():.2f}$ to ${_cr.max():.2f}$ at the feature-extraction budget)",
     "portfolio_domain.cost_ratio_fail_over_ok")
_rgx = S["rugged_exploratory"]
addl("conjunto rugoso", f"has {GATE['n_rugged']} instances under five BBOB instances per function and "
     f"{GATEF['n_rugged']} under one", "b3_gate + b3_gate_frozen")
addl("rugosas que son redes", rf"${_rgx['n_rugged_hen']}$ of the ${_rgx['n_rugged_all']}$ rugged instances "
     "are networks", "stats_v3.rugged_exploratory")
_wo = sorted(_rgx["winners_outside_hen"].values())
assert _wo == ["CMA-ES", "GA"], _wo

# presupuesto, poblacion
addl("B1 PSO 1x y 16x", rf"(${B1['level_1']['gap_median']['PSO']:.3f}$ at the standard budget, "
     rf"${B1['level_16']['gap_median']['PSO']:.3f}$ at $16\times$)", "b1_analysis")
addl("B1 4x", rf"(${B1['level_4']['gap_median']['CMA-ES']:.3f}$ against "
     rf"${B1['level_4']['gap_median']['PSO']:.3f}$)", "b1_analysis")
_pw = sorted({B4[f"pso_{n}"]["pso_wins"] for n in (10, 20, 40, 80)})
_cw = sorted({B4[f"pso_{n}"]["cma_wins"] for n in (10, 20, 40, 80)})
assert len(_pw) == 2 and len(_cw) == 2, (_pw, _cw)
addl("B4 victorias", f"CMA-ES won {_cw[0]} or {_cw[1]} of the 19 base cases and PSO {_pw[0]} or {_pw[1]}",
     "b4_analysis")

# limitaciones y reproducibilidad
_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
_rd = [BD["cases"][c]["reading"] for c in ("CSTR_N2", "CSTR_N3", "CSTR_N5")]
assert all(r["conversion_active"] and abs(r["reactors"][0]["T"] - r["temperature_limit"])
           <= 1e-3 * r["temperature_limit"] and 50.45 < r["reactors"][0]["V"] < 499.55 for r in _rd)
_fin = [x for r in _rd for x in r["reactors"][1:]]
_fin_tc = sum(x["Tc"] >= 340.0 - 1e-3 * 60.0 for x in _fin)
_fin_v = sum(x["V"] <= 50.0 + 1e-3 * 450.0 for x in _fin)
assert _fin_tc == len(_fin)
addl("reactores de acabado en cota", f"place the coolant temperatures of all {_WORDS[len(_fin)]} finishing "
     f"reactors, and {_WORDS[_fin_v]} of their {_WORDS[len(_fin)]} volumes, on the bounds", "best_designs")
assert all(BD["cases"][c]["reading"]["n_active_at_lower_pressure_bound"] == 1
           for c in ("FLASH_S2", "FLASH_S3", "FLASH_S4"))
addl("familia: CMA-ES", rf"from $0.{round(1000 * a1['CMA-ES']['welch']['p']):03d}$ to "
     rf"${FAM['CMA-ES']['familia_6v24']['p']:.2f}$", "family_sensitivity")
addl("familia en conclusiones", rf"${FAM['PSO']['familia_6v24']['p']:.2f}$ when whole families are the units",
     "family_sensitivity")
addl_si("recomprobacion de semillas (SI)", rf"reran ${SRK['n_runs'] // 1000}{{,}}{SRK['n_runs'] % 1000:03d}$ runs",
     "seed_regression_recheck")
assert SRK["rerun_equals_30seed_file"] == SRK["n_runs"]
_fi = [SRG["independent_by_optimizer"][o]["frac_bit_identical"] for o in ("DE", "PSO", "NelderMead", "random")]
addl_si("regresion de semillas (SI)", rf"bit for bit in {round(100 * min(_fi))} to {round(100 * max(_fi))}\% of runs",
     "seed_regression.independent_by_optimizer")
assert all(SRG["independent_by_optimizer"][o]["frac_bit_identical"] == 1.0 for o in ("GA", "SA"))
assert max(SRG["independent_by_optimizer"][o]["max_rel_diff"] for o in ("DE", "PSO", "NelderMead", "random")) < 2e-15
addl("conjunta en conclusiones", rf"{si(_jb['share_process']['CMA-ES'])}, against {si(_jb['share_bbob']['CMA-ES'])} "
     "on BBOB under those changes", "sensitivity_extras.joint_both")
addl("NM permutacion", rf"$p={a1['NelderMead']['welch']['p']:.3f}$ under the Welch test and "
     rf"$p={a1['NelderMead']['stud_perm']['p']:.3f}$ under the permutation test", "stats_v3.a1.NelderMead")
assert BD["max_excess_over_min_seven"] < 1e-4
addl("mejores puntos que no son el minimo de los siete", f"In {BD['n_not_lowest_recorded']} of the "
     f"{BD['n_cases']} cases another optimizer recorded a lower value, by less than "
     r"\SI{0.01}{\percent}", "best_designs")
ISPn = json.loads((V3 / "instance_space_v3.json").read_text())
addl("vecino del mismo caso base", rf"In ${ISPn['nn_process_is_process_same_base_case']}$ of those "
     rf"${ISPn['nn_process_is_process']}$ cases", "instance_space_v3")
_c5c, _c5s = HF["cells"]["5H5C|cf0"], HF["cells"]["5H5C|saturating"]
addl("HEN: DE a d=75", rf"Its excess is ${_c5['excess_over_pso']['DE']:.2f}$ in the main runs, "
     rf"${_c5c['excess_over_pso']['DE']:.2f}$ without the fixed charge and "
     rf"${_c5s['excess_over_pso']['DE']:.2f}$ under the saturating encoding", "hen_fixed_charge.cells")
_a1c = json.loads((V3 / "a5_null_control.json").read_text())["cells"]
_a2c = json.loads((V3 / "a5_null_control_v2.json").read_text())["cells"]
_bmax = max(max(c["fpr_bootstrap"] for c in _a1c), max(c["fpr_boot_v1"] for c in _a2c))
addl("bootstrap percentil descalibrado", rf"(up to ${_bmax:.3f}$ at $\alpha=0.05$", "a5_null_control (v1 y v2)")
addl("escala unitaria en Discussion", rf"from {si(a1['CMA-ES']['proc_frac'])} to "
     rf"{si(_nm['share_process']['CMA-ES'])}", "sensitivity_extras.cmaes_norm")


# --- REACTOR -----------------------------------------------------------------
_hc = _dq[_dq.instance.isin(["CSTR_N2", "CSTR_N3", "CSTR_N5"])].groupby("instance").hc_rate.mean()
addl("REACTOR sin estado unico estable", rf"intermediate at ${_hc.min():.2f}$ to ${_hc.max():.2f}$",
     "portfolio_domain.hc_rate")
# 2026-12-03: el caption de la figura de estados ya no repite las cifras (nota de
# Gomez-Castro sobre captions largos); su comprobacion pasa a la frase de BATCH que
# entro al texto con ese recorte.
_cb = _dq[_dq.instance.isin(["BATCH_P5", "BATCH_P10", "BATCH_P20"])].groupby("instance").clean_rate.mean()
assert _cb["BATCH_P5"] < _cb["BATCH_P10"] < _cb["BATCH_P20"], _cb
addl("BATCH mas limpia al refinar la discretizacion",
     rf"rises as its discretization is refined and reaches ${_cb['BATCH_P20']:.3f}$",
     "portfolio_domain.clean_rate")
_gf, _ge = GATEF["concentration"], GATE["concentration"]
_gp = GATE["gate_pass_by_family"]
assert _gp["STHE"] and not _gp["REACTOR"] and sum(_gp.values()) == 5, _gp
addl("mapeo STHE", rf"STHE meets it with a fall from {si(_gf['STHE']['top2_conc'], 0)} to "
     rf"{si(_ge['STHE']['top2_conc'], 0)}", "b3_gate + b3_gate_frozen")
addl("mapeo REACTOR", rf"whose concentration falls from {si(_gf['REACTOR']['top2_conc'], 0)} to "
     rf"{si(_ge['REACTOR']['top2_conc'], 0)}", "b3_gate + b3_gate_frozen")
addl("mapeo: cinco familias", "With the 21 features five families meet it and one does not", "b3_gate")
_both = [f for f in _gp if _gp[f] and NN["additional_without_earlier_undefined_features"]["gate_pass_by_family"][f]]
assert sorted(_both) == ["BATCH", "COLUMN", "FLASH", "HEN"], _both
addl("mapeo: familias estables en 4.4", "HEN, COLUMN, FLASH and BATCH meet it with both feature sets", "b3_gate + b3_nn_lists")
addl("mapeo: familias estables en Conclusiones", f"map {_WORDS[len(_both)]} of the six families stably", "b3_gate + b3_nn_lists")
_m_sthe = round(100 * (GATE["gate_drop_threshold"] - (_gf["STHE"]["top2_conc"] - _ge["STHE"]["top2_conc"])))
assert _m_sthe == 2, _m_sthe
addl("margen de STHE en el mapeo", "With the 21 features STHE meets the criterion by about two points and REACTOR fails it",
     "b3_gate")


# --- reflexion por caso base, empates del mapeo, tau y presupuesto -------------
_pbc = json.loads((V3 / "pso_boundary.json").read_text())["part_b"]["per_base_case_gap"]["per_case"]
_cs = [_pbc[c] for c in ("CSTR_N2", "CSTR_N3", "CSTR_N5")]
assert all(e["sign_test_seeds_p_holm19"] > 0.05 for e in _cs)
addl("REACTOR con reflexion", "reflection raised the median paired gap of PSO by "
     + ", ".join(f"${e['median_paired_gap']:.3f}$" for e in _cs[:2]) + f" and ${_cs[2]['median_paired_gap']:.3f}$, "
     f"and it was worse on {_cs[0]['seeds_reflect_worse']}, {_cs[1]['seeds_reflect_worse']} and "
     f"{_cs[2]['seeds_reflect_worse']} of the 30 seeds", "pso_boundary.part_b.per_base_case_gap")
_nnx = json.loads((V3 / "b3_nn_lists.json").read_text())["expanded_i1_i5"]["counts_by_family"]
_bt = sorted(_nnx["BATCH"].items(), key=lambda kv: -kv[1])
assert _bt[0][0] == "f11" and _bt[1][1] == _bt[2][1] == _bt[3][1] > _bt[4][1], _bt
addl("BATCH: empate en el segundo puesto", "its second place is a tie between "
     + ", ".join(rf"\texttt{{{f}}}" for f, _ in sorted(_bt[1:4])[:2]) + rf" and \texttt{{{sorted(_bt[1:4])[2][0]}}}, "
     f"with {_bt[1][1]} instances each", "b3_nn_lists")
_rt = sorted(_nnx["REACTOR"].items(), key=lambda kv: -kv[1])
assert _rt[1][1] == _rt[2][1] > _rt[3][1], _rt
addl("REACTOR: empate en el segundo puesto", "is a tie between "
     + rf"\texttt{{{_rt[1][0]}}} and \texttt{{{_rt[2][0]}}}", "b3_nn_lists")
addl("conclusiones: tau sobre cuotas con ambos cambios",
     rf"the rank correlation of the win shares is then ${_jb['tau_no_random']:+.2f}$", "sensitivity_extras.joint_both")
_lead = {L: B1[f"level_{L}"]["gap_median"]["PSO"] - B1[f"level_{L}"]["gap_median"]["CMA-ES"] for L in (1, 4, 16)}
assert _lead[4] > _lead[1] and _lead[16] > _lead[1] and min(_lead.values()) > 0, _lead

# --- el manuscrito declara cuantas cantidades se comprueban: que no se desfase -
# signos que los patrones con abs() dan por sentados
assert a1["CMA-ES"]["welch"]["diff"] < 0 and a1["GA"]["welch"]["diff"] < 0
assert a1["SA"]["diff_cluster_means"] < 0 and a1["NelderMead"]["diff_cluster_means"] < 0
assert _nm["welch"]["CMA-ES"]["diff"] < 0 and _nb["welch"]["CMA-ES"]["diff"] < 0
assert _sh["PSO reflect"]["process"] < 0 < _sh["CMA-ES unit scale"]["process"]
assert _sj["PSO"]["process"] < 0 < _sj["CMA-ES"]["process"]
_l21 = [x["ratio"] for x in json.loads((R / "lambda_sweep_extra.json").read_text())["usable21"]["per_instance"]]
add("barrido de lambda con 21 features", rf"displaces\s+it\s+by\s+only\s+\${min(_l21):.2f}\$\s+to\s+\${max(_l21):.2f}\$",
    "lambda_sweep_extra.usable21")
add("escala unitaria en el resumen", rf"its\s+process\s+share\s+rose\s+to\s+{pct(_nm['share_process']['CMA-ES'])}\\%\s+in\s+unit-scaled",
    "sensitivity_extras.cmaes_norm")
add("escala unitaria en conclusiones", rf"CMA-ES\s+rises\s+to\s+\\SI\{{{pct(_nm['share_process']['CMA-ES'])}\}}\{{\\percent\}}\s+of\s+the\s+process",
    "sensitivity_extras.cmaes_norm")
add("reflexion en conclusiones", rf"PSO\s+share\s+of\s+the\s+suite\s+from\s+\\SI\{{{pct(a1['PSO']['proc_frac'])}\}}\{{\\percent\}}\s+to\s+"
    rf"\\SI\{{{pct(_rf['share_process']['PSO'])}\}}\{{\\percent\}}", "stats_v3.a1 + sensitivity_extras.pso_reflect")
add("reflexion en 4.2", rf"{100*abs(_sh['PSO reflect']['process']):.1f}\s+points\s+less\s+than\s+with\s+projection",
    "sensitivity_extras.share_shift_by_variant")
P_B = json.loads((V3 / "pso_boundary.json").read_text())["part_b"]
_wc0 = P_B["win_counts_by_family_stored"]["PSO"]; _wc1 = P_B["win_counts_by_family_with_reflect"]["PSO"]
def _cnt(x): return f"{x:g}"
addl("reflexion por familia", f"PSO won {_cnt(_wc1['HEN'])} of the 27 network instances instead of {_cnt(_wc0['HEN'])}, "
     f"and {_cnt(_wc1['STHE'])} of the 31 shell-and-tube instances instead of {_cnt(_wc0['STHE'])}", "pso_boundary.part_b.win_counts")
addl("reflexion STHE en Discusion", f"raised them from {_cnt(_wc0['STHE'])} to {_cnt(_wc1['STHE'])} of the 31 shell-and-tube", "pso_boundary.part_b.win_counts")
assert _wc1["HEN"] <= _wc0["HEN"] / 2 + 0.5, (_wc0["HEN"], _wc1["HEN"])
addl("reflexion en BBOB", f"on BBOB it raised PSO's share by {100 * abs(_sh['PSO reflect']['bbob']):.2f} points", "sensitivity_extras.share_shift_by_variant")
def _sci_txt(v):
    import math
    d = _p_dec(v)
    if d is not None:
        return d
    e = math.floor(math.log10(abs(v))); return f"{v / 10**e:.1f}\\times10^{{{e}}}"
_sn = XR["cmaes_norm"]["wilcoxon_gap_pso_cmaes_base"]; _sj2 = XR["joint_both"]["wilcoxon_gap_pso_cmaes_base"]
assert _sn["sign_test_p"] < 0.05 and _sj2["sign_test_p"] < 0.05 and _sn["p"] > 0.05
addl("signo en escala unitaria", rf"unit scaling alone ({_sn['n_cmaes_lower_gap']} of 19, $p={_sci_txt(_sn['sign_test_p'])}$)",
     "sensitivity_extras.cmaes_norm")
# 2026-11-21: retirado el check «signo en conclusiones»; la prueba post hoc sigue en 4.2.
addl("signo en la lectura conjunta", rf"on {_sj2['n_cmaes_lower_gap']} of 19 (sign test $p={_sj2['sign_test_p']:.3f}$)", "sensitivity_extras.joint_both")
_nmc = round(_nm["share_process"]["CMA-ES"] * 164)
addl("escala unitaria en instancias", f"{_nmc} of 164 instances, threshold {164 // 2}", "sensitivity_extras.cmaes_norm")
_lmax = max(x["ratio"] for x in LAM["per_instance"])
add("lambda max", rf"\${_rmin:.1f}\$\s+to\s+\${_lmax:.0f}\$\s+times\s+the\s+median\s+distance", "lambda_sweep_summary")
addl("STHE en f18", f"the other {_ex['STHE']['f18']} STHE", "b3_nn_lists")
_inv = sum(r["tau_band"] == "inversion" for r in XR.values()) \
    + (json.loads((V3 / "hen_fixed_charge.json").read_text())["suite_reading"]["tau_band"] == "inversion")
addl("tau en banda de inversion", f"its value of $-0.07$ in {['zero','one','two','three','four','five','six'][_inv]} analyses lies in the band of inversion",
     "sensitivity_extras + hen_fixed_charge")

# --- Escala unitaria de CMA-ES por caso base (run_scaling_clusters.py, 2026-11-21) ---
SC = json.loads((V3 / "scaling_clusters.json").read_text())
_w19, _c1, _c2 = SC["cuota"]["wilcoxon_19"], SC["cuota"]["C1_wilcoxon_sin_STHE"], SC["brecha"]["C2_wilcoxon_sin_STHE"]
assert _w19["down"] == 0 and not SC["criterios"]["C1"] and SC["criterios"]["C2"]
assert SC["cuota"]["max_victorias_por_caso_fuera_de_STHE"] <= 2 and _c1["down"] == 0
assert all(SC["por_caso_base"][c]["familia"] == "STHE" for c in SC["top2_base_cases"])
add("escala por caso base: cuota", rf"gained\s+win\s+share\s+on\s+{_w19['up']}\s+of\s+the\s+{_w19['n']}\s+base\s+cases\s+and\s+lost\s+it\s+on\s+none",
    "scaling_clusters.cuota.wilcoxon_19")
add("escala por caso base: Wilcoxon 19", rf"cluster\s+means,\s+\$p={_w19['p']:.3f}\$,\s+\$r={EFF['unit_scaling']['win_share_19']['r']:.2f}\$", "scaling_clusters.cuota.wilcoxon_19 + effect_sizes")
add("escala por caso base: dos casos de STHE", rf"Two\s+shell-and-tube\s+cases\s+account\s+for\s+{SC['top2_wins_gained']:g}\s+of\s+the\s+"
    rf"{SC['wins_gained_total']:g}\s+additional\s+wins", "scaling_clusters.top2_wins_gained")
add("escala por caso base: C1", rf"{_c1['n_nonzero']}\s+of\s+the\s+{_c1['n']}\s+base\s+cases\s+changed,\s+by\s+one\s+or\s+two\s+instances\s+each\s+"
    rf"\(\$p={_c1['p']:.3f}\$,\s+\$r={EFF['unit_scaling']['win_share_outside_STHE']['r']:.2f}\$\)", "scaling_clusters.cuota.C1_wilcoxon_sin_STHE + effect_sizes")
add("escala por caso base: C2", rf"on\s+{_c2['down']}\s+of\s+the\s+{_c2['n_nonzero']}\s+other\s+base\s+cases\s+with\s+a\s+nonzero\s+change\s+"
    rf"\(\$p={_c2['p']:.3f}\$,\s+\$r={EFF['unit_scaling']['gap_outside_STHE']['r']:.2f}\$\)", "scaling_clusters.brecha.C2_wilcoxon_sin_STHE + effect_sizes")
add("escala por caso base: mediana de brecha", rf"was\s+{abs(_c2['median_nonzero']):.4f}\s+in\s+relative\s+gap",
    "scaling_clusters.brecha.C2_wilcoxon_sin_STHE.median_nonzero")

# --- Cotejo MILP con los mejores diseños de HEN (run_milp_best_known.py, 2026-11-21) ---
MBK = json.loads((R / "milp_best_known.json").read_text())["casos"]
assert all(MBK[c]["cota_se_cumple"] for c in ("2H2C", "3H3C", "5H5C"))
add("MILP: servicios + fijo del mejor diseño",
    r"comes\s+to\s+" + r",\s+".join(rf"\${MBK[c]['razon_servicios_mas_fijo']:.3g}\$" for c in ("2H2C", "3H3C"))
    + rf"\s+and\s+\${MBK['5H5C']['razon_servicios_mas_fijo']:.3g}\$\s+times\s+the\s+MILP\s+optimum",
    "milp_best_known.razon_servicios_mas_fijo")
# 2026-11-21 (M3): los TAC pasaron a la tabla del SI; el texto da el sentido de cada caso.
assert MBK["2H2C"]["razon_tac"] < 1 and MBK["5H5C"]["razon_tac"] < 1 and MBK["3H3C"]["razon_tac"] > 1
addl("MILP: TAC del mejor diseño frente al del MILP", rf"cost less than the MILP designs in 2H2C and 5H5C and "
     rf"\SI{{{round(100 * (MBK['3H3C']['razon_tac'] - 1))}}}{{\percent}} more in 3H3C", "milp_best_known.razon_tac")

# --- Victorias de PSO por familia en 4.1 (pso_boundary.part_b, 2026-11-21) ---
add("PSO: victorias en redes", rf"{_cnt(_wc0['HEN'])}\s+of\s+its\s+{_cnt(sum(_wc0.values()))}\s+wins\s+are\s+heat-exchanger\s+networks",
    "pso_boundary.part_b.win_counts_by_family_stored")

# --- Perfiles de desempeno (run_performance_profiles.py, observacion M1, 2026-11-21) ---
PP = json.loads((V3 / "performance_profiles.json").read_text())
_pp0, _pp1 = PP["configuraciones"]["stored"], PP["configuraciones"]["joint_both"]
_x0, _x1 = _pp0["process"]["cruce_exacto"], _pp1["process"]["cruce_exacto"]
assert _x0["pso_sigue_arriba"] and _x1["pso_sigue_arriba"]
assert _pp0["bbob"]["CMA-ES_igual_o_arriba_en_toda_la_malla"] and _pp1["bbob"]["CMA-ES_igual_o_arriba_en_toda_la_malla"]
assert not any(PP["criterios"].values())
_f0, _f1 = _pp0["process"]["fracciones"]["0.1"], _pp1["process"]["fracciones"]["0.1"]
assert _f0["PSO"] > _f0["CMA-ES"] and _f1["CMA-ES"] > _f1["PSO"]
_fam0 = _pp0["process"]["familia_mas_de_0.1"]
_miss = PP["fallas_CMA-ES_HEN_STHE"]
assert _miss["HEN"]["max_abs_cambio_mediana_CMA-ES"] == 0 and _miss["HEN"]["mediana_cociente_mejor_mediana"] > 1
assert _miss["STHE"]["n_fallas_dos_cambios"] == 0 and _miss["STHE"]["mediana_cociente_mediana_CMA-ES"] < 1
assert _miss["HEN"]["n_fallas_principal"] == _fam0["HEN"]["CMA-ES"] and _miss["STHE"]["n_fallas_principal"] == _fam0["STHE"]["CMA-ES"]
_P1, _P2, _P3 = (PP["pruebas"][k]["wilcoxon"] for k in ("P1", "P2", "P3"))
add("perfiles: cruce principal", rf"overtook\s+that\s+of\s+CMA-ES\s+on\s+the\s+process\s+suite\s+at\s+\$\\varepsilon={_x0['eps']:.3f}\$\s+and\s+never\s+fell\s+below\s+it\s+again",
    "performance_profiles.stored.process.cruce_exacto")
addl("perfiles: 10 % en proceso", rf"within the tolerance on {si(_f0['PSO'])} of the process instances, compared with "
     rf"{si(_f0['CMA-ES'])} for CMA-ES and {si(_f0['DE'])} for DE", "performance_profiles.stored.process.fracciones")
addl("perfiles: fallas de CMA-ES", f"CMA-ES missed it on {sum(v['CMA-ES'] for v in _fam0.values())} instances, "
     f"{_fam0['HEN']['CMA-ES']} networks and {_fam0['STHE']['CMA-ES']} shell-and-tube instances among them",
     "performance_profiles.stored.process.familia_mas_de_0.1")
addl("perfiles: P1", rf"on {_P1['up']} of the {_P1['n']} and less often on {_P1['down']} (exact signed-rank test, $p={_P1['p']:.3f}$, $r={_P1['rank_biserial']:.2f}$)",
     "performance_profiles.pruebas.P1")
addl("perfiles: P2", rf"on {_P2['up']} against {_P2['down']} without the networks ($p={_P2['p']:.2f}$, $r={_P2['rank_biserial']:.2f}$)",
     "performance_profiles.pruebas.P2")
add("perfiles: cruce con dos cambios", rf"profile\s+of\s+PSO\s+did\s+not\s+exceed\s+that\s+of\s+CMA-ES\s+below\s+\$\\varepsilon={_x1['eps']:.2f}\$",
    "performance_profiles.joint_both.process.cruce_exacto")
addl("perfiles: 10 % con dos cambios", rf"that of CMA-ES covered {si(_f1['CMA-ES'])} of the process instances and that of PSO "
     rf"{si(_f1['PSO'])} ($p={_P3['p']:.2f}$, $r={_P3['rank_biserial']:.2f}$)", "performance_profiles.joint_both + pruebas.P3")
addl("perfiles: redes con dos cambios", f"and {_miss['HEN']['n_fallas_dos_cambios']} of the {_miss['HEN']['n_fallas_principal']} "
     f"misses remained", "performance_profiles.fallas_CMA-ES_HEN_STHE.HEN")
addl("perfiles: 10 % en la Discusion", rf"lowest median on {si(_f0['PSO'])} of the process instances and that of "
     rf"CMA-ES on {si(_f0['CMA-ES'])}", "performance_profiles.stored.process.fracciones")
assert max(_f0, key=_f0.get) == "PSO" and max(_f1, key=_f1.get) == "CMA-ES"
addl("perfiles: inversion en Conclusiones", r"The optimizer that most often comes within \SI{10}{\percent} of the lowest "
     r"median also changes, from PSO in the main configuration to CMA-ES with both changes",
     "performance_profiles.fracciones 0.1 (lider en cada configuracion)")
addl("recomendacion de tolerancia", rf"the CMA-ES share fell from {si(a1['CMA-ES']['proc_frac'])} to "
     rf"{si(TT['tol_1e-02_primary']['share_process']['CMA-ES'])} when medians within",
     "stats_v3.a1 + sens_tie_tolerance.tol_1e-02_primary")

# --- M3, segunda pasada (2026-11-21): cifras que salieron del texto principal ---
# Viven en la Tabla 2 (lecturas), la Tabla 3 (mapeo) o en tablas del SI que
# make_si_tables.py y make_si_sensitivity_tables.py escriben desde los mismos JSON
# (a1_contrasts, sens_ranks, sens_leaders, sens_family_gaps) o en la prosa del SI
# sobre corridas sin punto evaluable. Se retiran sus checks de texto.
RETIRADOS_M3 = {
    "p exploratorio SA", "SA diff", "NM diff", "NM p", "NM permutacion",
    "gate texto HEN", "gate texto COLUMN", "BATCH: empate en el segundo puesto",
    "REACTOR: empate en el segundo puesto", "vecinos REACTOR", "vecinos STHE",
    "reflect share CMA-ES", "reflect cuotas CMA-ES y DE", "norm Holm", "norm familia",
    "tau IC superior por lectura", "empates tau", "rango HEN CMA-ES", "rango HEN PSO",
    "rangos medios BBOB", "rangos medios proceso", "conjunta rangos medios",
    "lideres por caso base", "conjunta cuotas proceso", "conjunta cuotas BBOB",
    "cambio proceso PSO", "cambio proceso CMA-ES", "corridas sin punto evaluable, reparto",
}
_n_antes = len(checks)
checks[:] = [c for c in checks if c[0] not in RETIRADOS_M3]
assert _n_antes - len(checks) == len(RETIRADOS_M3), (_n_antes, len(checks))
# Reapuntados: las mismas cifras siguen en el texto con otra redaccion.
add("cambio proceso PSO (Discusion)", rf"PSO's\s+share\s+of\s+the\s+process\s+suite\s+by\s+{100*abs(_sh['PSO reflect']['process']):.1f}\s+points",
    "sensitivity_extras.share_shift_by_variant")
add("cambio proceso CMA-ES (Discusion)", rf"CMA-ES\s+share\s+of\s+the\s+process\s+suite\s+by\s+{100*abs(_sh['CMA-ES unit scale']['process']):.1f}\s+points",
    "sensitivity_extras.share_shift_by_variant")
addl("corridas sin punto evaluable, reparto", f"{_rw['by_optimizer']['CMA-ES']} of CMA-ES and "
     f"{_rw['by_optimizer']['NelderMead']} of Nelder-Mead, all on", "sensitivity_extras.runs_without_evaluable_point")
addl("conjunta CMA-ES en BBOB", rf"it won {si(_jb['share_bbob']['CMA-ES'])} there", "sensitivity_extras.joint_both")

# --- Continuidad de Taborek (run_taborek_continuity.py, menor m8 y M3, 2026-11-21) ---
TB = json.loads((V3 / "taborek_continuity.json").read_text())
_ri = TB["cociente_banda_superior_entre_inferior"]
_fac = lambda x: max(x, 1 / x)
_j = [_fac(v) for v in _ri["j45_impreso"].values()]
_f = sorted(_fac(v) for v in _ri["f90_impreso"].values())
_all = _j + _f
assert all(abs(v - 1) < 0.01 for k in ("j45_modelo", "f90_modelo") for v in _ri[k].values())
assert f"{min(_j):.1f}" == f"{max(_j):.1f}"
addl("Taborek en Metodos", rf"by factors of ${min(_all):.1f}$ to ${max(_all):.1f}$", "taborek_continuity")
addl_si("Taborek a1 en el SI", rf"breaks continuity at both edges of the band by a factor of ${min(_j):.1f}$",
        "taborek_continuity.j45_impreso")
addl_si("Taborek b2 en el SI", rf"$0.220$ breaks it by factors of ${_f[0]:.1f}$ and ${_f[1]:.1f}$",
        "taborek_continuity.f90_impreso")
addl_si("Taborek en la leyenda del SI", rf"lies a factor of ${min(_j):.1f}$ below both neighboring bands",
        "taborek_continuity.j45_impreso")
addl_si("Taborek b2 en la leyenda del SI", rf"lies factors of ${_f[0]:.1f}$ and ${_f[1]:.1f}$ above them",
        "taborek_continuity.f90_impreso")
_otro = abs(TB["mayor_escalon_otros_bordes"]["cociente"] - 1)
addl_si("Taborek: otros bordes", rf"step by at most \SI{{{100 * _otro:.1f}}}{{\percent}}", "taborek_continuity.mayor_escalon_otros_bordes")

# --- Concentracion de las victorias y contrastes de los siete optimizadores
# (run_win_concentration.py) ---
WC = json.loads((V3 / "win_concentration.json").read_text())
_wa, _ws = WC["analyses"], WC["summary_by_optimizer"]
assert len(_wa) == 11
_ties_k = ("tol_1e-03_primary", "tol_1e-02_primary")
# ningun contraste pasa Holm en ninguna configuracion; con empates, solo CMA-ES a 1e-2
assert all(min(_wa[k]["contrast"][o]["p_holm7"] for o in _wa[k]["contrast"]) >= 0.05 for k in _wa if k not in _ties_k)
_pasan = {(o, k) for o, s in _ws.items() for k in s["analyses_holm_below_0.05"]}
assert _pasan == {("CMA-ES", "tol_1e-02_primary")}, _pasan
addl("resumen: ningun contraste pasa Holm", "no optimizer's win share differed significantly between the suites "
     "after the Holm correction, in any configuration tested with ties limited to equal medians",
     "win_concentration.summary_by_optimizer")
addl("conclusiones: ningun contraste pasa Holm", "No per-optimizer contrast between the suites was significant after the Holm "
     "correction in any configuration we tested", "win_concentration.summary_by_optimizer")
_df = _wa["stored"]["wins_by_family"]["DE"]
assert (_df["FLASH"] + _df["STHE"]) / sum(_df.values()) > 0.9
addl("DE: victorias por familia", f"{_cnt(_df['FLASH'] + _df['STHE'])} of its {_cnt(sum(_df.values()))} wins are flash cascades "
     f"({_cnt(_df['FLASH'])}) and shell-and-tube exchangers ({_cnt(_df['STHE'])})", "win_concentration.stored")
addl("resumen: familias de DE", "Differential evolution won more of the process suite than of BBOB, mostly in the flash "
     "and shell-and-tube families", "win_concentration.stored")
addl("GA en todos los analisis (4.2)", rf"and GA at most {si(max(_ga_p))}, against at least {si(min(_ga_b))}",
     "sensitivity_extras + sens_tie_tolerance + hen")
addl("Holm de DE y GA en todos los analisis", rf"adjusted $p$ ranges from ${_ws['DE']['holm_min']:.3f}$ to "
     rf"${_ws['DE']['holm_max']:.2f}$ for DE and from ${_ws['GA']['holm_min']:.3f}$ to ${_ws['GA']['holm_max']:.2f}$ for GA",
     "win_concentration.summary_by_optimizer")
_dj = _wa["joint_both"]["wins_by_family"]["DE"]
assert _wa["joint"]["wins_by_family"]["DE"] == _dj
addl("DE con los dos cambios", f"With both changes, {_cnt(_dj['FLASH'])} of its {_cnt(sum(_dj.values()))} wins are flash cascades",
     "win_concentration.joint_both")
_below = WC["DE_outside_FLASH_below_BBOB"]["analyses"]
assert _below == ["cmaes_norm", "cmaes_norm_both", "joint", "joint_both"], _below
_dn, _dk = (_wa[k]["share_process_outside_FLASH"]["DE"] for k in ("cmaes_norm", "joint_both"))
addl("DE fuera de FLASH", rf"{si(_dn)}, or {si(_dk)} with both changes, below its BBOB share of at least "
     rf"{si(min(_wa[k]['share_bbob']['DE'] for k in _below))}", "win_concentration.share_process_outside_FLASH")
addl("conclusiones: DE fuera de FLASH", "the DE share outside the flash family was below its BBOB share",
     "win_concentration.DE_outside_FLASH_below_BBOB")
# 2026-11-26 (pasada de fluidez): lectura de tau con los dos cambios, derivada de las cuotas
_jo = [o for o in _jb["share_process"] if o != "random"]
_jc = [(a, b) for a, b in _it.combinations(_jo, 2)
       if (_jb["share_process"][a] - _jb["share_process"][b]) * (_jb["share_bbob"][a] - _jb["share_bbob"][b]) > 0]
assert len(_jo) == 6 and sum("CMA-ES" in p for p in _jc) == 5
addl("pares concordantes con ambos cambios", f"they order {len(_jc)} of the 15 pairs alike, the five pairs that include CMA-ES among them",
     "sensitivity_extras.joint_both (derivado)")
_cm = _wa["tol_1e-02_primary"]["contrast"]["CMA-ES"]
add("CMA-ES a 1e-2, unico que pasa Holm", rf"\(difference\s+\$-{abs(_cm['diff']):.3f}\$,\s+\$p=" + _sci(_cm["p"])
    + rf"\$,\s+adjusted\s+\$p={_cm['p_holm7']:.3f}\$\)", "win_concentration.tol_1e-02_primary")
_sg = WC["sigma0_over_width"]
_st = [v for k, v in _sg.items() if k.startswith("STHE")]
assert len(_st) == 4 and all(v["n_vars_at_max"] == 2 for v in _st)
assert max(v["max"] for v in _st) - min(v["max"] for v in _st) < 1e-9
addl("paso inicial en STHE", rf"the isotropic step is ${_st[0]['max']:.1f}$ times the full range of the two narrowest variables "
     rf"and {si(_st[0]['min'], 0)} of the widest", "win_concentration.sigma0_over_width")
_half = [v for k, v in _sg.items() if k.startswith(("CSTR", "FLASH"))]
assert len(_half) == 6 and all(2 * v["n_vars_step_exceeds_range"] == v["d"] for v in _half)
assert all(v["n_vars_step_exceeds_range"] == 0 for k, v in _sg.items() if k.startswith(("HEN", "BATCH", "COL")))
addl("paso inicial en REACTOR y FLASH", "in REACTOR and FLASH it exceeds the range of half of the variables",
     "win_concentration.sigma0_over_width")
add_si("SI: CMA-ES a 1e-2", rf"\(difference\s+\$-{abs(_cm['diff']):.3f}\$,\s+\$p=" + _sci(_cm["p"])
       + rf"\$,\s+adjusted\s+\$p={_cm['p_holm7']:.3f}\$\)", "win_concentration.tol_1e-02_primary")
addl_si("SI: familias de DE", f"{_cnt(_df['FLASH'] + _df['STHE'])} of the {_cnt(sum(_df.values()))} DE wins are flash cascades and "
        f"shell-and-tube exchangers, and with both changes {_cnt(_dj['FLASH'])} of {_cnt(sum(_dj.values()))} are flash cascades",
        "win_concentration.stored + joint_both")
assert all(v["n_vars_step_exceeds_range"] == _st[0]["n_vars_step_exceeds_range"] for v in _st)
addl_si("SI: paso inicial", f"exceeds the range of {_st[0]['n_vars_step_exceeds_range']} of the {_st[0]['d']} variables in STHE",
        "win_concentration.sigma0_over_width")
# el texto cita secciones del SI por numero (Section~S9): que el orden no se desfase
_SEC_SI = ["si:search", "si:lambda", "si:stability", "si:usage", "si:instances", "si:reactor", "si:evaluators",
           "si:timing", "si:designs", "si:milp", "si:verification", "si:a5", "si:hardening", "si:sensitivity",
           "si:params"]   # S15, parametros de las 164 instancias (2026-12-03); el texto la cita como Section~S15
assert re.findall(r"\\section\{[^}]*\}\\label\{(si:[^}]*)\}", SITEX) == _SEC_SI, "cambio el orden de las secciones del SI"
assert re.findall(r"\\subsection\{[^}]*\}\\label\{(si:[^}]*)\}", SITEX) == ["si:family"], "S12.1 ya no es si:family"
addl("resumen: cambio maximo en BBOB", rf"Its BBOB share varied by at most {100*X['max_abs_bbob_share_shift']:.2f} points",
     "sensitivity_extras.max_abs_bbob_share_shift")

# ganador de las instancias BBOB mas cercanas
def _pts(c): return f"{100 * c:.1f}"
_n0, _n1 = NNW["stored"], NNW["joint_both"]
addl("vecino: principal, un vecino", rf"also won the process instance in {si(_n0['k=1']['share'])} of the cases, and in "
     rf"{si(_n0['k=5']['share'])} when the five nearest instances vote", "nearest_winner.stored")
addl("vecino: referencia", rf"the best single optimizer on BBOB, is right in {si(_n0['always_CMA-ES']['share'])}", "nearest_winner.stored")
addl("vecino: diferencia principal", rf"one neighbor is ${_pts(_n0['k=1']['difference'])}$ points (95\% bootstrap interval over base cases "
     rf"$[{_pts(_n0['k=1']['ci95'][0])}, {_pts(_n0['k=1']['ci95'][1])}]$)", "nearest_winner.stored.k=1")
addl("vecino: dos cambios", rf"the three figures are {si(_n1['k=1']['share'])}, {si(_n1['k=5']['share'])} and "
     rf"{si(_n1['always_CMA-ES']['share'])}", "nearest_winner.joint_both")
addl("vecino: diferencia con dos cambios", rf"difference is ${_pts(_n1['k=1']['difference'])}$ points "
     rf"($[{_pts(_n1['k=1']['ci95'][0])}, {_pts(_n1['k=1']['ci95'][1])}]$)", "nearest_winner.joint_both.k=1")
assert all(c[k]["difference"] < 0 for c in (_n0, _n1) for k in ("k=1", "k=5"))   # «less often», «not a better guide»
addl_si("vecino (SI): principal", rf"the score is {_pts(_n0['k=1']['share'])}\% for $k=1$ and {_pts(_n0['k=5']['share'])}\% for $k=5$, against "
        rf"{_pts(_n0['always_CMA-ES']['share'])}\% (differences of ${_pts(_n0['k=1']['difference'])}$ points, "
        rf"$[{_pts(_n0['k=1']['ci95'][0])}, {_pts(_n0['k=1']['ci95'][1])}]$, and ${_pts(_n0['k=5']['difference'])}$ points, "
        rf"$[{_pts(_n0['k=5']['ci95'][0])}, {_pts(_n0['k=5']['ci95'][1])}]$)", "nearest_winner.stored")
addl_si("vecino (SI): dos cambios", rf"it is {_pts(_n1['k=1']['share'])}\% and {_pts(_n1['k=5']['share'])}\%, against "
        rf"{_pts(_n1['always_CMA-ES']['share'])}\% (${_pts(_n1['k=1']['difference'])}$ points, "
        rf"$[{_pts(_n1['k=1']['ci95'][0])}, {_pts(_n1['k=1']['ci95'][1])}]$, and ${_pts(_n1['k=5']['difference'])}$ points, "
        rf"$[{_pts(_n1['k=5']['ci95'][0])}, {_pts(_n1['k=5']['ci95'][1])}]$)", "nearest_winner.joint_both")
_ew = EFF["pso_vs_cmaes_gap"]
addl_si("r por analisis (SI)", rf"for the main runs ($r={_ew['stored']['r']:.2f}$), ${_ew['pso_reflect']['p']:.2f}$ with PSO reflection on either suite "
        rf"($r={_ew['pso_reflect']['r']:.2f}$) and ${_ew['cmaes_stds']['p']:.2f}$ with a per-variable step ($r={_ew['cmaes_stds']['r']:.2f}$). "
        rf"It is ${_ew['cmaes_norm']['p']:.3f}$ ($r={_ew['cmaes_norm']['r']:.2f}$) with unit scale on either suite and with both changes",
        "effect_sizes.pso_vs_cmaes_gap")
assert _ew["cmaes_norm"]["p"] == _ew["joint_both"]["p"] and _ew["cmaes_norm"]["r"] == _ew["joint_both"]["r"]
assert all(_ew[a]["r"] == _ew[b]["r"] for a, b in (("pso_reflect", "pso_reflect_both"), ("cmaes_norm", "cmaes_norm_both"), ("joint", "joint_both")))

# --- M4 (2026-12-15): de donde vienen las cuotas de GA y DE, Discusion --------
# Victorias con la regla principal (Ec. de empates, credito 1/k) desde las corridas
# guardadas, y vecinos mas cercanos con cinco instancias por funcion (b3_nn_lists).
def _wins_by(path):
    _d = _pd.read_csv(path)
    _m = _d.groupby(["instance", "optimizer"])["best"].median().unstack()
    _lo = _m.min(axis=1)
    _t = _m.sub(_lo, axis=0).le(1e-9 * _pd.concat([_lo.abs(), _pd.Series(1.0, index=_lo.index)], axis=1).max(axis=1), axis=0)
    return _t.div(_t.sum(axis=1), axis=0)
_WB = _wins_by(V3 / "baselines_bbob5_30seeds.csv")
_fb = _WB.index.str.extract(r"_(f\d\d)_")[0].values
_byf = _WB.groupby(_fb).sum()
_ga_all = _WB["GA"].sum(); _ga3 = _byf.loc[["f03", "f04", "f20"], "GA"].sum()
assert abs(_ga_all - round(_ga_all)) < 1e-9 and abs(_ga3 - round(_ga3)) < 1e-9
_nn = json.loads((V3 / "b3_nn_lists.json").read_text())["expanded_i1_i5"]["counts_by_family"]
_nn3 = sum(v for fam in _nn.values() for f, v in fam.items() if f in ("f03", "f04", "f20"))
addl("GA en f03, f04 y f20", f"{round(_ga3)} of its {round(_ga_all)} BBOB wins are on", "baselines_bbob5_30seeds + regla de empates")
addl("vecinos en f03, f04 y f20", f"Only {_nn3} of the 164 process", "b3_nn_lists.expanded_i1_i5")
assert sum(_nn["FLASH"].values()) == 27 and _nn["FLASH"].get("f11") == 27
addl("FLASH en f11", "All 27 flash instances have the", "b3_nn_lists.expanded_i1_i5")
_n11 = int((_fb == "f11").sum()); _de11 = _byf.loc["f11", "DE"]
addl("DE en f11", f"DE wins {round(_de11)} of the {_n11} BBOB instances", "baselines_bbob5_30seeds")
_sth = _nn["STHE"]; _k3 = ("f10", "f12", "f18")
assert sum(_sth.get(f, 0) for f in _k3) > sum(_sth.values()) / 2   # "mostly"
_cm3 = _byf.loc[list(_k3), "CMA-ES"].sum(); _n3 = int(sum((_fb == f).sum() for f in _k3))
addl("CMA-ES en f10, f12 y f18", f"CMA-ES wins {round(_cm3)} of the {_n3} BBOB instances", "baselines_bbob5_30seeds")
_WP = _wins_by(V3 / "baselines_process_30seeds.csv")
_WP = _WP[~_WP.index.str.startswith("HENYG")]
assert len(_WP) == 164
_bat = _WP[_WP.index.str.startswith("BATCH")]
addl("BATCH en f11", f"{_nn['BATCH']['f11']} batch instances map to", "b3_nn_lists.expanded_i1_i5")
addl("CMA-ES en BATCH", f"wins {round(_bat['CMA-ES'].sum())} of the {len(_bat)} batch instances", "baselines_process_30seeds")

_n_total = len(checks) + len(checks_si) + 1
add("conteo declarado en Reproducibility", rf"checks\s+{_n_total}\s+quantities",
    "len(checks) de este script")


def main() -> None:
    bad = []
    for label, pattern, source in checks:
        if not re.search(pattern, TEX):
            bad.append((label, pattern, source))
    for label, pattern, source in checks_si:
        if not re.search(pattern, SITEX):
            bad.append((label + " [SI]", pattern, source))
    for label, pattern, source in bad:
        print(f"  [FALTA] {label:24s} patron /{pattern}/  (fuente: {source})")
    n = len(checks) + len(checks_si)
    ok = n - len(bad)
    print(f"\n=== {ok}/{n} numeros del manuscrito verificados contra artefactos "
          f"({len(checks)} en main.tex, {len(checks_si)} en SI.tex) ===")
    if bad:
        print("FAIL: los patrones de arriba no aparecen en main.tex o SI.tex con el valor del artefacto.")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
