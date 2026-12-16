"""
Solver configuration for DRO-HENS framework.
Toggle between HiGHS (open-source), Gurobi, or GAMS.
Set env var DRO_HENS_SOLVER=gams to switch (default: highs).
GAMS uses CPLEX as the sub-solver by default.
"""
import os
import pyomo.environ as pyo

ACTIVE_SOLVER = os.environ.get("DRO_HENS_SOLVER", "highs")

# GAMS sub-solver: cplex, gurobi, scip, cbc, highs
GAMS_MIP_SOLVER = os.environ.get("DRO_HENS_GAMS_SOLVER", "cplex")

# Path to GAMS installation
import platform as _platform
if _platform.system() == "Windows":
    GAMS_PATH = r"C:\GAMS\53"
else:
    GAMS_PATH = "/Library/Frameworks/GAMS.framework/Versions/53/Resources"

SOLVER_OPTIONS = {
    "highs": {
        "factory_name": "appsi_highs",
        "options": {
            "mip_rel_gap": 1e-3,
            "time_limit": 3600.0,
            "threads": 0,
            "output_flag": False,
        },
    },
    "gurobi": {
        "factory_name": "gurobi",
        "options": {
            "MIPGap": 1e-4,
            "TimeLimit": 3600,
            "Threads": 0,
            "OutputFlag": 0,
        },
    },
    "gams": {
        "factory_name": "gams",
        "options": {},
    },
}


def get_solver(name=None, time_limit=None, mip_gap=None, verbose=False):
    name = (name or ACTIVE_SOLVER).lower()
    if name not in SOLVER_OPTIONS:
        raise ValueError(
            f"Unknown solver '{name}'. Choose 'highs', 'gurobi', or 'gams'.")

    cfg = SOLVER_OPTIONS[name]

    # --- GAMS solver ---
    if name == "gams":
        # Ensure GAMS is in PATH
        gams_path = GAMS_PATH
        if gams_path not in os.environ.get("PATH", ""):
            os.environ["PATH"] = gams_path + os.pathsep + os.environ.get("PATH", "")

        solver = pyo.SolverFactory("gams")
        if not solver.available():
            print("[WARN] 'gams' unavailable, falling back to 'highs'.")
            return get_solver("highs", time_limit, mip_gap, verbose)

        # Store solve kwargs to be used later
        gap = mip_gap if mip_gap is not None else 1e-4
        add_opts = [f"option optcr = {gap};"]
        if time_limit is not None:
            add_opts.append(f"option reslim = {float(time_limit)};")
        if not verbose:
            add_opts.append("option solprint = off;")
            add_opts.append("option limrow = 0;")
            add_opts.append("option limcol = 0;")

        solver._gams_options = {
            "solver": GAMS_MIP_SOLVER,
            "add_options": add_opts,
        }

        return solver

    # --- HiGHS / Gurobi solvers ---
    solver = pyo.SolverFactory(cfg["factory_name"])

    if not solver.available():
        fallbacks = ["gams", "highs", "gurobi"]
        for alt in fallbacks:
            if alt != name:
                print(f"[WARN] '{name}' unavailable, trying '{alt}'.")
                try:
                    return get_solver(alt, time_limit, mip_gap, verbose)
                except Exception:
                    continue
        raise RuntimeError("No solver available (tried highs, gurobi, gams).")

    opts = dict(cfg["options"])
    if time_limit is not None:
        key = "time_limit" if name == "highs" else "TimeLimit"
        opts[key] = float(time_limit)
    if mip_gap is not None:
        key = "mip_rel_gap" if name == "highs" else "MIPGap"
        opts[key] = float(mip_gap)
    if verbose:
        key = "output_flag" if name == "highs" else "OutputFlag"
        opts[key] = True if name == "highs" else 1

    for k, v in opts.items():
        solver.options[k] = v
    return solver


def solve_with_solver(solver, model, tee=False):
    """
    Wrapper to call solver.solve() with correct kwargs for each solver type.
    Use this instead of calling solver.solve() directly when GAMS might be used.
    """
    if hasattr(solver, '_gams_options'):
        # GAMS solver: pass options as keyword arguments
        gams_opts = solver._gams_options
        return solver.solve(
            model,
            solver=gams_opts.get("solver", GAMS_MIP_SOLVER),
            add_options=gams_opts.get("add_options", []),
            tee=tee,
        )
    else:
        return solver.solve(model, tee=tee)
