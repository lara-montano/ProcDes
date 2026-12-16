"""Etapa A del cross-check: resolver el MILP de X1 (HiGHS) en los tres casos.

Corre con el python del SISTEMA (tiene pyomo+highspy; el venv la1 no).
No modifica nada de X1: solo importa y resuelve. Salida: results/milp_optima.json
"""
import json
import sys
from pathlib import Path

# X1 se archivo el 2026-10-29; det_hens.py, solver_config.py y case_studies.py
# viven ahora en la1/vendor/ (copias literales del codigo del proyecto X1).
X1_CODE = Path(__file__).resolve().parent / "la1" / "vendor"
sys.path.insert(0, str(X1_CODE))

from case_studies import get_case          # noqa: E402
from det_hens import solve_deterministic_hens  # noqa: E402

out = {}
for name in ["2H2C", "3H3C", "5H5C"]:
    case = get_case(name)
    r = solve_deterministic_hens(case, solver_name="highs", time_limit=600)
    out[name] = {k: float(r[k]) for k in
                 ("milp_obj", "fixed_cost", "utility_cost", "area_cost", "TAC")
                 if k in r}
    out[name]["status"] = r.get("status", "?")
    print(f"{name}: status={out[name]['status']}  milp_obj={out[name].get('milp_obj')}")

Path("results/milp_optima.json").write_text(json.dumps(out, indent=2))
print("results/milp_optima.json escrito")
