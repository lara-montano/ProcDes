"""Continuidad de las correlaciones de Taborek en los bordes de banda (menor m8, 2026-11-21).

MOTIVO
------
El modelo STHE usa a1 = 1.498 en la banda 10 < Re_s <= 100 del arreglo a 45 grados, donde
Kakac et al. y Serth y Lestina imprimen 0.498, y b2 = +0.022 en la banda 1e3 < Re_s <= 1e4
del arreglo a 90 grados, donde Serth y Lestina imprimen 0.220 (Kakac et al., +0.022). La
revision del 2026-11-21 (m8) pidio mostrar en el SI la discontinuidad que justifica esas
elecciones. Este script evalua j (Colburn) y f (friccion del banco ideal) con la tabla y la
funcion de evaluacion del propio modelo (la1/vendor/sthe_model.py: _JF_RANGES y
_jf_eval_row) y con la variante impresa, y calcula el cociente entre bandas vecinas en cada
borde. No cambia el modelo ni vuelve a correr optimizadores.

COMPROBACIONES (fijadas antes de correr)
----------------------------------------
- Con los coeficientes del modelo, el cociente entre bandas vecinas en Re_s = 10 y 100
  (j, 45 grados) y en Re_s = 1e3 y 1e4 (f, 90 grados) esta a menos de 3 % de 1.
- Con el valor impreso, cada uno de esos cocientes se aparta de 1 por un factor mayor
  que 2.
ANADIDO TRAS LA PRIMERA CORRIDA (descriptivo): el mayor escalon entre bandas vecinas en
todos los demas bordes de las tablas del modelo (30, 45 y 90 grados; j y f), porque la
figura deja ver uno de 5 % en Re_s = 1e3 del arreglo a 45 grados, propio de los ajustes
publicados.
El factor (1.33/ptr)^a o ^b depende solo de Re_s y del arreglo, asi que es el mismo a
ambos lados de un borde y el cociente no depende del paso relativo ptr; las curvas se
dibujan con ptr = 1.25.

Salida: results/v3/taborek_continuity.json
Uso:    ~/.venvs/la1/bin/python run_taborek_continuity.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from la1.portfolio.sthe import _import_sthe  # misma carga del modelo que el evaluador

_, _sm, _ = _import_sthe()
_JF_RANGES, _jf_eval_row = _sm._JF_RANGES, _sm._jf_eval_row

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "v3" / "taborek_continuity.json"
PTR = 1.25
RE = np.logspace(0, 5, 501)


def band_row(table, Re):
    for row in table:
        if Re <= row[0]:
            return row
    return table[-1]


def curve(table, which):
    k = 0 if which == "j" else 1
    return [_jf_eval_row(band_row(table, r), r, PTR)[k] for r in RE]


def edge_ratio(table, edge, which):
    """Valor de la banda de arriba entre el de la banda de abajo, evaluados en el borde."""
    k = 0 if which == "j" else 1
    lo = next(row for row in table if edge <= row[0])
    hi = table[table.index(lo) + 1]
    return _jf_eval_row(hi, edge, PTR)[k] / _jf_eval_row(lo, edge, PTR)[k]


def main() -> None:
    model45, model90 = _JF_RANGES[45], _JF_RANGES[90]
    assert model45[1][0] == 100 and model45[1][1] == 1.498
    assert model90[3][0] == 10000 and model90[3][6] == 0.022
    printed45 = copy.deepcopy(model45)
    printed45[1] = (100, 0.498) + tuple(model45[1][2:])
    printed90 = copy.deepcopy(model90)
    printed90[3] = tuple(model90[3][:6]) + (0.220,) + tuple(model90[3][7:])

    ratios = {
        "j45_modelo": {str(e): edge_ratio(model45, e, "j") for e in (10, 100)},
        "j45_impreso": {str(e): edge_ratio(printed45, e, "j") for e in (10, 100)},
        "f90_modelo": {str(e): edge_ratio(model90, e, "f") for e in (1000, 10000)},
        "f90_impreso": {str(e): edge_ratio(printed90, e, "f") for e in (1000, 10000)},
    }
    for k in ("j45_modelo", "f90_modelo"):
        assert all(abs(v - 1) < 0.03 for v in ratios[k].values()), (k, ratios[k])
    for k in ("j45_impreso", "f90_impreso"):
        assert all(max(v, 1 / v) > 2 for v in ratios[k].values()), (k, ratios[k])

    otros = {}
    for lay, table in _JF_RANGES.items():
        for e in (10, 100, 1000, 10000):
            for w in ("j", "f"):
                if (lay, e, w) in ((45, 10, "j"), (45, 100, "j"), (90, 1000, "f"), (90, 10000, "f")):
                    continue
                otros[f"{lay}_{w}_{e:g}"] = edge_ratio(table, e, w)
    peor = max(otros, key=lambda k: abs(otros[k] - 1))
    out = {"fecha": "2026-11-21", "script": "run_taborek_continuity.py", "ptr": PTR,
           "otros_bordes_modelo": otros, "mayor_escalon_otros_bordes": {"borde": peor, "cociente": otros[peor]},
           "cociente_banda_superior_entre_inferior": ratios,
           "Re": RE.tolist(),
           "j45": {"modelo": curve(model45, "j"), "impreso": curve(printed45, "j")},
           "f90": {"modelo": curve(model90, "f"), "impreso": curve(printed90, "f")}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(ratios, indent=1))
    print('mayor escalon en los demas bordes:', peor, round(otros[peor], 4))
    print(f"-> {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
