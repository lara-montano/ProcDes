"""Filas de las tablas del SI con los parametros de las 164 instancias.

MOTIVO (2026-12-03): un coautor pidio definir los 164 problemas en un anexo, para quien
no lea el codigo. Las tablas listan, por familia, los parametros que cambian entre las
variantes de un caso base y el peso de penalizacion lambda de cada instancia.

DE DONDE SALEN LOS VALORES: del evaluador mismo. Cada instancia guarda su caso (o su
diccionario de parametros) en la funcion objetivo: STHE y COLUMN en `case`, HEN como
argumento por defecto, REACTOR, FLASH y BATCH en `p` (`params` en el caso base de BATCH);
el caso base de FLASH usa `flash.BASE_PARAMS`. Asi la tabla no puede discrepar del codigo.

CRITERIO (escrito antes de correr): las 164 instancias deben coincidir en nombre con
results/instance_definitions.json, el registro congelado que audita
audit_reproducibility.py, y cada lambda debe coincidir con el impreso ahi dentro de su
precision de cuatro cifras (diferencia relativa < 1e-3). Si algo falla, no se escribe nada.

TABLA DE CORRIENTES (2026-12-04): va transpuesta para ocupar un tercio de las filas. Por
caso base, las filas son corriente y magnitud (T_in, T_out, FCp) y las columnas, el caso
base y sus variantes. El encabezado de columnas (Base, v00 a v07) esta en SI.tex; el script
comprueba que cada caso base tenga justo esas variantes y las mismas corrientes en el mismo
orden.

Uso:  python make_si_instance_parameters.py
Escribe manuscrito/SI/tables/params_<familia>.tex (solo filas; encabezados y captions
estan en SI.tex).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from la1.portfolio import batch, column, flash, hen, reactor, sthe  # noqa: E402

OUT = HERE / "manuscrito" / "SI" / "tables"
FROZEN = json.loads((HERE / "results" / "instance_definitions.json").read_text())
MODULES = {"STHE": sthe, "HEN": hen, "COLUMN": column,
           "REACTOR": reactor, "FLASH": flash, "BATCH": batch}


def cells(fn) -> dict:
    return {n: c.cell_contents for n, c in zip(fn.__code__.co_freevars, fn.__closure__ or ())}


def tex_name(name: str) -> str:
    return name.replace("_", r"\_")


def fx(x: float, dec: int) -> str:
    return f"{x:.{dec}f}"


def sci(x: float, sig: int = 3) -> str:
    """Notacion cientifica en LaTeX con `sig` cifras significativas."""
    m, e = f"{x:.{sig - 1}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def ordered(mod) -> list:
    """Cada caso base seguido de sus variantes retenidas, en orden de variante."""
    base = mod.load_all()
    keep, _ = mod.load_variants(8)
    out = []
    for b in base:
        out.append(b)
        out += sorted((v for v in keep if v.name.startswith(b.name + "_v")), key=lambda v: v.name)
    assert len(out) == len(base) + len(keep), mod.__name__
    return out


def frozen_lambda(name: str) -> float:
    m = re.findall(r"lambda=([0-9.]+(?:e[+-]?[0-9]+)?)", FROZEN[name])
    assert m, name
    return float(m[-1])


def params(inst) -> tuple[dict, float]:
    """Parametros que usa el evaluador y su lambda."""
    fn, c = inst.fn, cells(inst.fn)
    if inst.domain == "HEN":
        case, lam = fn.__defaults__
        return case, float(lam)
    if inst.domain in ("STHE", "COLUMN"):
        return c["case"], float(c["lam_eff"])
    if inst.domain == "REACTOR":
        return c["p"], float(c["lam"])
    if inst.domain == "FLASH":
        return (c["p"] if "p" in c else flash.BASE_PARAMS), float(c["lam_eff"])
    if inst.domain == "BATCH":
        return (c["p"] if "p" in c else c["params"]), float(c["lam_eff"])
    raise KeyError(inst.domain)


def row(inst, p: dict, lam: float) -> list[str]:
    n = tex_name(inst.name)
    if inst.domain == "STHE":
        c0 = 273.15    # los casos de STHE se publicaron en grados Celsius
        return [n, fx(p["T_h_in_0"] - c0, 1), fx(p["T_c_in_0"] - c0, 1), fx(p["T_h_out_0"] - c0, 1),
                fx(p["m_h_0"], 2), fx(p["m_c_0"], 2), fx(1e4 * p["R_f_t_0"], 2),
                fx(1e4 * p["R_f_s_0"], 2), fx(p["dP_t_max"] / 1e3, 1),
                fx(p["dP_s_max"] / 1e3, 1), sci(lam)]
    if inst.domain == "HEN":
        u, co = p["utilities"], p["costs"]
        return [n, fx(p["DTmin"], 2), fx(p["U"], 2), fx(co["Cf"], 0), fx(co["Ca"], 1),
                fx(co["Chu"], 2), fx(co["Ccu"], 2), fx(u["hot"]["Tin"], 1),
                fx(u["cold"]["Tin"], 1), fx(u["cold"]["Tout"], 1), sci(lam)]
    if inst.domain == "COLUMN":
        return [n, fx(p["alpha"], 3), fx(p["zF"], 3), fx(p["F"], 1), fx(p["purity"], 4),
                fx(p["recovery"], 2), sci(lam)]
    if inst.domain == "REACTOR":
        return [n, fx(p["q_flow"], 1), fx(p["cA_in"], 3), fx(p["T_in"], 1),
                fx(p["ua0"] / 1e4, 3), fx(p["conv_target"], 4), sci(lam)]
    if inst.domain == "FLASH":
        z = p["z_feed"]
        return [n, fx(z[0], 3), fx(z[1], 3), fx(z[2], 3), fx(p["F"], 1), fx(p["T_feed"], 1),
                fx(p["recovery_target"], 3), fx(inst.bounds[0, 0], 1), fx(inst.bounds[0, 1], 1),
                sci(lam)]
    if inst.domain == "BATCH":
        return [n, sci(p["k01"]), sci(p["k02"]), fx(p["cA0"], 3), fx(p["batch_time"], 1),
                fx(p["yield_target"], 3), sci(lam)]
    raise KeyError(inst.domain)


VARIANT_COLS = [f"v{i:02d}" for i in range(8)]   # encabezado de la tabla en SI.tex
STREAM_ROWS = ((r"$T_{\mathrm{in}}$ (K)", "Tin", 1), (r"$T_{\mathrm{out}}$ (K)", "Tout", 1),
               (r"$F\!C_p$ (kW/K)", "FCp", 2))


def streams_of(p: dict) -> list[dict]:
    return p["hot_streams"] + p["cold_streams"]


def body(groups: list[list[list[str]]]) -> str:
    lines = []
    for g, rows in enumerate(groups):
        if g:
            lines.append(r"\midrule")
        lines += [" & ".join(r) + r" \\" for r in rows]
    return "\n".join(lines) + "\n"


def body_streams(groups: list[list[tuple]]) -> str:
    """Corrientes de HEN transpuestas: por caso base, filas = corriente y magnitud y
    columnas = caso base y variantes; espacio entre corrientes, linea entre casos base."""
    lines = []
    for g, insts in enumerate(groups):
        base = insts[0][0].name
        assert "_v" not in base, base
        cols = [inst.name[len(base) + 1:] for inst, _ in insts[1:]]
        assert cols == VARIANT_COLS, (base, cols)
        sts = [streams_of(p) for _, p in insts]
        names = [s["name"] for s in sts[0]]
        assert all([s["name"] for s in st] == names for st in sts), base
        if g:
            lines.append(r"\midrule")
        for k, name in enumerate(names):
            if k:
                lines.append(r"\addlinespace[2pt]")
            for j, (label, key, dec) in enumerate(STREAM_ROWS):
                head = [tex_name(base) if k == j == 0 else "", name if j == 0 else "", label]
                lines.append(" & ".join(head + [fx(st[k][key], dec) for st in sts]) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    tables: dict[str, list[list[list[str]]]] = {}
    names = []
    for fam, mod in MODULES.items():
        groups, streams = [], []
        for inst in ordered(mod):
            p, lam = params(inst)
            ref = frozen_lambda(inst.name)
            assert abs(lam - ref) <= 1e-3 * abs(ref), (inst.name, lam, ref)
            names.append(inst.name)
            r = row(inst, p, lam)
            if "_v" not in inst.name:
                groups.append([])
                streams.append([])
            groups[-1].append(r)
            if fam == "HEN":
                streams[-1].append((inst, p))
        tables[fam.lower()] = groups
        if fam == "HEN":
            stream_groups = streams
    assert len(names) == 164 and set(names) == set(FROZEN), (len(names), set(FROZEN) ^ set(names))
    header = "% Generada por make_si_instance_parameters.py desde los evaluadores (ver su cabecera)\n"
    for key, groups in tables.items():
        (OUT / f"params_{key}.tex").write_text(header + body(groups), encoding="utf-8")
        print(f"params_{key}.tex: {sum(len(g) for g in groups)} filas")
    (OUT / "params_hen_streams.tex").write_text(header + body_streams(stream_groups), encoding="utf-8")
    n_rows = sum(3 * len(streams_of(g[0][1])) for g in stream_groups)
    n_streams = sum(len(streams_of(p)) for g in stream_groups for _, p in g)
    print(f"params_hen_streams.tex: {n_rows} filas ({n_streams} corrientes)")
    print("164 instancias; nombres y lambdas coinciden con results/instance_definitions.json")


if __name__ == "__main__":
    main()
