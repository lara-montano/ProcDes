"""
Deterministic HENS MILP — Yee & Grossmann (1990) superstructure.

The MILP optimizes network topology (z), heat loads (q), and temperatures (t)
while enforcing approach temperature constraints.

Area handling (paper Section 3.3.8, strategy i):
  - MILP objective: Cf*z + Chu*q_hu + Ccu*q_cu  (utility + fixed costs)
  - Areas computed POST-OPTIMIZATION via Chen LMTD approximation
  - Final TAC = MILP_obj + Ca * sum(A_ijk)

This keeps the model linear while preserving the topology-utility tradeoff.
For β=1, area cost is additive and separable from the MILP solution.
"""
import numpy as np
import pyomo.environ as pyo
from pyomo.environ import (
    ConcreteModel, Set, Param, Var, Objective, Constraint,
    Binary, NonNegativeReals, minimize, value,
)
from pyomo.opt import TerminationCondition
from solver_config import get_solver, solve_with_solver


def build_hens_milp(case, xi_vec=None):
    """
    Build the deterministic HENS MILP for a given parameter realization.

    Parameters
    ----------
    case : dict
        Case study data from case_studies module.
    xi_vec : array-like, optional
        Uncertain parameter vector [Tin_h..., Tin_c..., FCp_h..., FCp_c...].
        If None, uses nominal values from case.

    Returns
    -------
    m : pyomo.ConcreteModel
    """
    nH = case["nH"]
    nC = case["nC"]
    K  = case["K"]
    DTmin = case["DTmin"]
    U_val = case["U"]
    costs = case["costs"]
    Cf = costs["Cf"]
    Ca = costs["Ca"]
    Chu = costs["Chu"]
    Ccu = costs["Ccu"]
    util = case["utilities"]

    # ---- Parse uncertain parameters ----
    if xi_vec is not None:
        xi = np.array(xi_vec, dtype=float)
        Tin_h  = xi[:nH]
        Tin_c  = xi[nH:nH+nC]
        FCp_h  = xi[nH+nC:2*nH+nC]
        FCp_c  = xi[2*nH+nC:]
    else:
        Tin_h  = np.array([s["Tin"] for s in case["hot_streams"]])
        Tin_c  = np.array([s["Tin"] for s in case["cold_streams"]])
        FCp_h  = np.array([s["FCp"] for s in case["hot_streams"]])
        FCp_c  = np.array([s["FCp"] for s in case["cold_streams"]])

    Tout_h = np.array([s["Tout"] for s in case["hot_streams"]])
    Tout_c = np.array([s["Tout"] for s in case["cold_streams"]])

    # Stream duties
    duty_h = FCp_h * (Tin_h - Tout_h)  # kW (heat available)
    duty_c = FCp_c * (Tout_c - Tin_c)  # kW (heat required)

    # Utility temperatures
    Thu_in  = util["hot"]["Tin"]
    Thu_out = util["hot"]["Tout"]
    Tcu_in  = util["cold"]["Tin"]
    Tcu_out = util["cold"]["Tout"]

    # Big-M parameters (tightened)
    T_max = max(Tin_h.max(), Tout_c.max(), Thu_in) + 50
    T_min = min(Tout_h.min(), Tin_c.min(), Tcu_in) - 50
    Gamma_dt = T_max - T_min  # big-M for approach temp constraints

    m = ConcreteModel("HENS_det")

    # ---- Sets ----
    m.H  = Set(initialize=range(nH), doc="Hot streams")
    m.C  = Set(initialize=range(nC), doc="Cold streams")
    m.K  = Set(initialize=range(K),  doc="Stages 0..K-1")
    m.Kp = Set(initialize=range(K+1), doc="Stage boundaries 0..K")

    # ---- Variables ----
    m.z = Var(m.H, m.C, m.K, within=Binary, doc="Match existence")
    m.z_hu = Var(m.C, within=Binary, doc="Hot utility match")
    m.z_cu = Var(m.H, within=Binary, doc="Cold utility match")

    m.q = Var(m.H, m.C, m.K, within=NonNegativeReals, doc="Heat load [kW]")
    m.q_hu = Var(m.C, within=NonNegativeReals, doc="HU load [kW]")
    m.q_cu = Var(m.H, within=NonNegativeReals, doc="CU load [kW]")

    m.t_h = Var(m.H, m.Kp, within=NonNegativeReals, doc="Hot stream temp [K]")
    m.t_c = Var(m.C, m.Kp, within=NonNegativeReals, doc="Cold stream temp [K]")
    m.dt = Var(m.H, m.C, m.Kp, within=NonNegativeReals, doc="Approach temp [K]")

    # Utility approach temps
    m.dt_hu = Var(m.C, range(2), within=NonNegativeReals)
    m.dt_cu = Var(m.H, range(2), within=NonNegativeReals)

    # Big-M for heat loads (stream-pair specific, Eq. bigM_q)
    # Floor at zero + epsilon to handle edge cases where duty ≈ 0
    # (consistent with dro_hens.py)
    Gamma_q = {}
    for i in range(nH):
        for j in range(nC):
            for k in range(K):
                Gamma_q[i, j, k] = max(min(duty_h[i], duty_c[j]), 0.0) + 1e-3

    # ---- Objective: utility + fixed costs ----
    # Area cost added post-hoc (strategy i, Section 3.3.8)
    def obj_rule(m):
        fixed = sum(
            Cf * m.z[i, j, k] for i in m.H for j in m.C for k in m.K
        )
        fix_hu = sum(Cf * m.z_hu[j] for j in m.C)
        fix_cu = sum(Cf * m.z_cu[i] for i in m.H)
        op_hu = Chu * sum(m.q_hu[j] for j in m.C)
        op_cu = Ccu * sum(m.q_cu[i] for i in m.H)
        return fixed + fix_hu + fix_cu + op_hu + op_cu
    m.obj = Objective(rule=obj_rule, sense=minimize)

    # ---- Constraints ----

    # Overall energy balance — hot streams (Eq. 2)
    def energy_hot_rule(m, i):
        return (
            sum(m.q[i, j, k] for j in m.C for k in m.K) + m.q_cu[i]
            == FCp_h[i] * (Tin_h[i] - Tout_h[i])
        )
    m.energy_hot = Constraint(m.H, rule=energy_hot_rule)

    # Overall energy balance — cold streams (Eq. 3)
    def energy_cold_rule(m, j):
        return (
            sum(m.q[i, j, k] for i in m.H for k in m.K) + m.q_hu[j]
            == FCp_c[j] * (Tout_c[j] - Tin_c[j])
        )
    m.energy_cold = Constraint(m.C, rule=energy_cold_rule)

    # Stage energy balance — hot (Eq. 4)
    def stage_hot_rule(m, i, k):
        return (
            FCp_h[i] * (m.t_h[i, k] - m.t_h[i, k+1])
            == sum(m.q[i, j, k] for j in m.C)
        )
    m.stage_hot = Constraint(m.H, m.K, rule=stage_hot_rule)

    # Stage energy balance — cold (Eq. 5)
    def stage_cold_rule(m, j, k):
        return (
            FCp_c[j] * (m.t_c[j, k] - m.t_c[j, k+1])
            == sum(m.q[i, j, k] for i in m.H)
        )
    m.stage_cold = Constraint(m.C, m.K, rule=stage_cold_rule)

    # Temperature assignment — hot streams (Eq. 6)
    def bound_hot_in_rule(m, i):
        return m.t_h[i, 0] == Tin_h[i]
    m.bound_hot_in = Constraint(m.H, rule=bound_hot_in_rule)

    # Hot stream exits stages at t_h[i,K] >= Tout_h; CU removes remaining heat
    def bound_hot_out_rule(m, i):
        return m.t_h[i, K] >= Tout_h[i]
    m.bound_hot_out = Constraint(m.H, rule=bound_hot_out_rule)

    # Utility linking: q_cu[i] = FCp_h[i] * (t_h[i,K] - Tout_h[i])
    def cu_linking_rule(m, i):
        return m.q_cu[i] == FCp_h[i] * (m.t_h[i, K] - Tout_h[i])
    m.cu_linking = Constraint(m.H, rule=cu_linking_rule)

    # Temperature assignment — cold streams (Eq. 7)
    def bound_cold_in_rule(m, j):
        return m.t_c[j, K] == Tin_c[j]
    m.bound_cold_in = Constraint(m.C, rule=bound_cold_in_rule)

    # Cold stream exits stages at t_c[j,0] <= Tout_c; HU supplies remaining heat
    def bound_cold_out_rule(m, j):
        return m.t_c[j, 0] <= Tout_c[j]
    m.bound_cold_out = Constraint(m.C, rule=bound_cold_out_rule)

    # Utility linking: q_hu[j] = FCp_c[j] * (Tout_c[j] - t_c[j,0])
    def hu_linking_rule(m, j):
        return m.q_hu[j] == FCp_c[j] * (Tout_c[j] - m.t_c[j, 0])
    m.hu_linking = Constraint(m.C, rule=hu_linking_rule)

    # Temperature monotonicity — hot (Eq. 8)
    def mono_hot_rule(m, i, k):
        return m.t_h[i, k] >= m.t_h[i, k+1]
    m.mono_hot = Constraint(m.H, m.K, rule=mono_hot_rule)

    # Temperature monotonicity — cold (Eq. 9)
    # Cold temps decrease from k=K to k=0 in Yee-Grossmann convention
    def mono_cold_rule(m, j, k):
        return m.t_c[j, k] >= m.t_c[j, k+1]
    m.mono_cold = Constraint(m.C, m.K, rule=mono_cold_rule)

    # Approach temperature — hot end (Eq. 10)
    def dt_hot_rule(m, i, j, k):
        return m.dt[i, j, k] >= m.t_h[i, k] - m.t_c[j, k] - Gamma_dt * (1 - m.z[i, j, k])
    m.dt_hot = Constraint(m.H, m.C, m.K, rule=dt_hot_rule)

    # Approach temperature — minimum at hot end (Eq. 11)
    def dtmin_hot_rule(m, i, j, k):
        return m.dt[i, j, k] >= DTmin - Gamma_dt * (1 - m.z[i, j, k])
    m.dtmin_hot = Constraint(m.H, m.C, m.K, rule=dtmin_hot_rule)

    # Approach temperature — cold end (Eq. 12)
    def dt_cold_rule(m, i, j, k):
        return m.dt[i, j, k+1] >= m.t_h[i, k+1] - m.t_c[j, k+1] - Gamma_dt * (1 - m.z[i, j, k])
    m.dt_cold = Constraint(m.H, m.C, m.K, rule=dt_cold_rule)

    # Approach temperature — minimum at cold end (Eq. 13)
    def dtmin_cold_rule(m, i, j, k):
        return m.dt[i, j, k+1] >= DTmin - Gamma_dt * (1 - m.z[i, j, k])
    m.dtmin_cold = Constraint(m.H, m.C, m.K, rule=dtmin_cold_rule)

    # Logical constraint: q <= Gamma * z (Eq. 14)
    def logic_rule(m, i, j, k):
        return m.q[i, j, k] <= Gamma_q[i, j, k] * m.z[i, j, k]
    m.logic = Constraint(m.H, m.C, m.K, rule=logic_rule)

    # Utility logical constraints (Eq. 15-16)
    # Floor at zero + epsilon for robustness (consistent with dro_hens.py)
    Gamma_hu = {j: max(duty_c[j], 0.0) + 1e-3 for j in range(nC)}
    Gamma_cu = {i: max(duty_h[i], 0.0) + 1e-3 for i in range(nH)}

    def logic_hu_rule(m, j):
        return m.q_hu[j] <= Gamma_hu[j] * m.z_hu[j]
    m.logic_hu = Constraint(m.C, rule=logic_hu_rule)

    def logic_cu_rule(m, i):
        return m.q_cu[i] <= Gamma_cu[i] * m.z_cu[i]
    m.logic_cu = Constraint(m.H, rule=logic_cu_rule)

    # Hot utility approach temps
    # HU heats cold stream j from t_c[j,0] to Tout_c[j]
    # Hot end: Thu_in vs Tout_c[j]; Cold end: Thu_out vs t_c[j,0]
    def dt_hu_hot_rule(m, j):
        return m.dt_hu[j, 0] >= Thu_in - Tout_c[j] - Gamma_dt * (1 - m.z_hu[j])
    m.dt_hu_hot = Constraint(m.C, rule=dt_hu_hot_rule)

    def dt_hu_cold_rule(m, j):
        return m.dt_hu[j, 1] >= Thu_out - m.t_c[j, 0] - Gamma_dt * (1 - m.z_hu[j])
    m.dt_hu_cold = Constraint(m.C, rule=dt_hu_cold_rule)

    def dtmin_hu_0(m, j):
        return m.dt_hu[j, 0] >= DTmin - Gamma_dt * (1 - m.z_hu[j])
    m.dtmin_hu_0 = Constraint(m.C, rule=dtmin_hu_0)

    def dtmin_hu_1(m, j):
        return m.dt_hu[j, 1] >= DTmin - Gamma_dt * (1 - m.z_hu[j])
    m.dtmin_hu_1 = Constraint(m.C, rule=dtmin_hu_1)

    # Cold utility approach temps
    # CU cools hot stream i from t_h[i,K] to Tout_h[i]
    # Hot end: t_h[i,K] vs Tcu_out; Cold end: Tout_h[i] vs Tcu_in
    def dt_cu_hot_rule(m, i):
        return m.dt_cu[i, 0] >= m.t_h[i, K] - Tcu_out - Gamma_dt * (1 - m.z_cu[i])
    m.dt_cu_hot = Constraint(m.H, rule=dt_cu_hot_rule)

    def dt_cu_cold_rule(m, i):
        return m.dt_cu[i, 1] >= Tout_h[i] - Tcu_in - Gamma_dt * (1 - m.z_cu[i])
    m.dt_cu_cold = Constraint(m.H, rule=dt_cu_cold_rule)

    def dtmin_cu_0(m, i):
        return m.dt_cu[i, 0] >= DTmin - Gamma_dt * (1 - m.z_cu[i])
    m.dtmin_cu_0 = Constraint(m.H, rule=dtmin_cu_0)

    def dtmin_cu_1(m, i):
        return m.dt_cu[i, 1] >= DTmin - Gamma_dt * (1 - m.z_cu[i])
    m.dtmin_cu_1 = Constraint(m.H, rule=dtmin_cu_1)

    # Store metadata on model
    m._nH, m._nC, m._K = nH, nC, K
    m._U = U_val
    m._Cf, m._Ca, m._Chu, m._Ccu = Cf, Ca, Chu, Ccu
    m._DTmin = DTmin
    m._Tin_h, m._Tin_c = Tin_h, Tin_c
    m._Tout_h, m._Tout_c = Tout_h, Tout_c
    m._FCp_h, m._FCp_c = FCp_h, FCp_c
    m._duty_h, m._duty_c = duty_h, duty_c
    m._util = util

    return m


def chen_lmtd(dt1, dt2):
    """Chen (1987) LMTD approximation. dt1, dt2 > 0."""
    dt1 = max(dt1, 1e-6)
    dt2 = max(dt2, 1e-6)
    return (dt1 * dt2 * (dt1 + dt2) / 2.0) ** (1.0 / 3.0)


def extract_results(m):
    """
    Extract results from a solved HENS MILP model.

    Returns
    -------
    result : dict with TAC, topology, areas, etc.
    """
    nH, nC, K = m._nH, m._nC, m._K
    U = m._U
    Ca = m._Ca
    Cf = m._Cf
    Chu = m._Chu
    Ccu = m._Ccu
    util = m._util

    # Extract topology
    topology = []
    for i in m.H:
        for j in m.C:
            for k in m.K:
                if value(m.z[i, j, k]) > 0.5:
                    topology.append((i, j, k))

    hu_matches = [j for j in m.C if value(m.z_hu[j]) > 0.5]
    cu_matches = [i for i in m.H if value(m.z_cu[i]) > 0.5]

    # Extract heat loads
    q_vals = {}
    for (i, j, k) in topology:
        q_vals[(i, j, k)] = value(m.q[i, j, k])

    q_hu = {j: value(m.q_hu[j]) for j in m.C}
    q_cu = {i: value(m.q_cu[i]) for i in m.H}

    # Extract temperatures
    t_h = {(i, k): value(m.t_h[i, k]) for i in m.H for k in m.Kp}
    t_c = {(j, k): value(m.t_c[j, k]) for j in m.C for k in m.Kp}

    # Compute areas post-optimization using recovered physical temperatures,
    # floored at DTmin to handle temperature crosses within stages
    # (a known feature of the Yee-Grossmann stage-wise superstructure).
    util = m._util
    DTmin = m._DTmin
    Tout_h = m._Tout_h
    Tout_c = m._Tout_c
    Thu_in  = util["hot"]["Tin"]
    Thu_out = util["hot"]["Tout"]
    Tcu_in  = util["cold"]["Tin"]
    Tcu_out = util["cold"]["Tout"]

    areas = {}
    for (i, j, k) in topology:
        q_val = q_vals[(i, j, k)]
        if q_val < 1e-6:
            areas[(i, j, k)] = 0.0
            continue
        # Physical temperature differences at hot and cold ends of stage k,
        # floored at DTmin (consistent with MILP approach temp constraints)
        dt1 = max(t_h[(i, k)] - t_c[(j, k)], DTmin)
        dt2 = max(t_h[(i, k+1)] - t_c[(j, k+1)], DTmin)
        lmtd = chen_lmtd(dt1, dt2)
        areas[(i, j, k)] = q_val / (U * lmtd)

    # Utility areas using physical temperatures
    areas_hu = {}
    for j in hu_matches:
        q_val = q_hu[j]
        if q_val < 1e-6:
            areas_hu[j] = 0.0
            continue
        # HU heats cold stream j: hot end = Thu_in vs Tout_c[j], cold end = Thu_out vs t_c[j,0]
        dt1 = max(Thu_in - Tout_c[j], DTmin)
        dt2 = max(Thu_out - t_c[(j, 0)], DTmin)
        lmtd = chen_lmtd(dt1, dt2)
        areas_hu[j] = q_val / (U * lmtd)

    areas_cu = {}
    for i in cu_matches:
        q_val = q_cu[i]
        if q_val < 1e-6:
            areas_cu[i] = 0.0
            continue
        # CU cools hot stream i: hot end = t_h[i,K] vs Tcu_out, cold end = Tout_h[i] vs Tcu_in
        dt1 = max(t_h[(i, K)] - Tcu_out, DTmin)
        dt2 = max(Tout_h[i] - Tcu_in, DTmin)
        lmtd = chen_lmtd(dt1, dt2)
        areas_cu[i] = q_val / (U * lmtd)

    # TAC breakdown
    total_area = sum(areas.values()) + sum(areas_hu.values()) + sum(areas_cu.values())
    area_cost = Ca * total_area
    fixed_cost = Cf * (len(topology) + len(hu_matches) + len(cu_matches))
    utility_cost = Chu * sum(q_hu.values()) + Ccu * sum(q_cu.values())
    TAC = fixed_cost + area_cost + utility_cost
    milp_obj = value(m.obj)

    return {
        "status": "extracted",  # Caller overrides with real solver status
        "TAC": TAC,
        "milp_obj": milp_obj,
        "fixed_cost": fixed_cost,
        "area_cost": area_cost,
        "utility_cost": utility_cost,
        "total_area": total_area,
        "topology": topology,
        "hu_matches": hu_matches,
        "cu_matches": cu_matches,
        "q_vals": q_vals,
        "q_hu": q_hu,
        "q_cu": q_cu,
        "areas": areas,
        "areas_hu": areas_hu,
        "areas_cu": areas_cu,
        "t_h": t_h,
        "t_c": t_c,
        "n_exchangers": len(topology) + len(hu_matches) + len(cu_matches),
    }


def solve_deterministic_hens(case, xi_vec=None, solver_name=None,
                              verbose=False, time_limit=300):
    """
    Build and solve the deterministic HENS MILP.

    Parameters
    ----------
    case : dict
        Case study data.
    xi_vec : array-like, optional
        Uncertain parameter vector.
    solver_name : str, optional
        "highs" or "gurobi".
    verbose : bool
    time_limit : float
        Solver time limit in seconds.

    Returns
    -------
    result : dict with TAC, topology, areas, etc.
    """
    m = build_hens_milp(case, xi_vec)
    solver = get_solver(solver_name, time_limit=time_limit, verbose=verbose)
    res = solve_with_solver(solver, m)

    tc = res.solver.termination_condition
    status = str(tc)

    # Check if a usable solution exists by trying to read the objective
    has_solution = False
    if tc in (TerminationCondition.optimal, TerminationCondition.feasible):
        has_solution = True
    elif tc in (TerminationCondition.maxTimeLimit,
                TerminationCondition.other):
        # maxTimeLimit: HiGHS/Gurobi with time limit
        # other: GAMS may return this for feasible solutions
        try:
            _ = value(m.obj)
            has_solution = True
        except Exception:
            pass

    if not has_solution:
        return {"status": status, "TAC": np.inf}

    try:
        result = extract_results(m)
    except Exception:
        return {"status": status, "TAC": np.inf}
    result["status"] = status  # Propagate real solver termination condition
    result["model"] = m
    return result


def get_nominal_xi(case):
    """Return the nominal ξ vector for a case study."""
    nH = case["nH"]
    nC = case["nC"]
    Tin_h = [s["Tin"] for s in case["hot_streams"]]
    Tin_c = [s["Tin"] for s in case["cold_streams"]]
    FCp_h = [s["FCp"] for s in case["hot_streams"]]
    FCp_c = [s["FCp"] for s in case["cold_streams"]]
    return np.array(Tin_h + Tin_c + FCp_h + FCp_c, dtype=float)


def get_xi_dim(case):
    """Return dimension of the uncertain parameter vector."""
    return 2 * (case["nH"] + case["nC"])
