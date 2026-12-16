"""Las 24 funciones BBOB como instancias del portafolio.

Se envuelven con el MISMO contrato que las instancias de proceso para que el
pipeline de features no distinga entre unas y otras: mismo muestreo Sobol, mismo
presupuesto por dimension, mismas features, misma normalizacion a [0,1]^d.

Fuente: `ioh` (IOHexperimenter), que expone la implementacion de referencia de
BBOB. Verificado el 2026-07-24 que f(x_opt) == f_opt en f1, f8, f15 y f21, y que
la Esfera reproduce ||x-x_opt||^2, tras forzar numpy 1.24.4 por compatibilidad
con pflacco (ioh declara numpy>=2 pero opera correctamente con 1.24.4).

Todas las funciones BBOB son continuas, sin restricciones y siempre evaluables:
por construccion, `status` es siempre OK. Ese contraste con las instancias de
proceso —que viven casi enteramente fuera de especificacion— es parte del
resultado, no un defecto del muestreo.
"""
from __future__ import annotations

import numpy as np

from ..instance import Status
from .live import LiveInstance

N_FUNCTIONS = 24
BBOB_INSTANCE = 1          # instancia BBOB fija; las replicas varian el DoE, no la funcion


def load_bbob(fid: int, d: int, bbob_instance: int = BBOB_INSTANCE) -> LiveInstance:
    import ioh

    p = ioh.get_problem(fid, instance=bbob_instance, dimension=d,
                        problem_class=ioh.ProblemClass.BBOB)
    lb = np.asarray(p.bounds.lb, float)
    ub = np.asarray(p.bounds.ub, float)

    def fn(x: np.ndarray) -> tuple[float, Status]:
        return float(p(x)), Status.OK

    return LiveInstance(
        name=f"BBOB_f{fid:02d}_d{d}",
        domain="BBOB",
        bounds=np.column_stack([lb, ub]),
        var_names=tuple(f"x{i+1}" for i in range(d)),
        var_types=("cont",) * d,
        source=f"ioh BBOB f{fid} instance {bbob_instance}, d={d} ({p.meta_data.name})",
        fn=fn,
    )


def load_all(dims: tuple[int, ...]) -> list[LiveInstance]:
    return [load_bbob(fid, d) for d in dims for fid in range(1, N_FUNCTIONS + 1)]
