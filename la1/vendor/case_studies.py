"""
Benchmark case studies for DRO-HENS.

Case 1: Yee & Grossmann (1990) — 2H/2C (small)
Case 2: Björk & Westerlund (2002) — 3H/3C (medium), adapted
Case 3: 5H/5C (large), adapted from Pho & Lapidus (1973)

Each returns a dict with stream data, utility specs, cost parameters,
and uncertain parameter definitions for DRO experiments.
"""
import numpy as np


def case_yee_grossmann_2h2c():
    """
    Yee & Grossmann (1990): 2 hot / 2 cold streams.
    Reference: Comput. Chem. Eng. 14(10), 1165–1184.
    Note: Cost parameters differ from the original (Cf=100 added to
    avoid spurious matches; Ca, Chu, Ccu scaled for DRO experiments).
    """
    hot_streams = [
        {"name": "H1", "Tin": 443.0, "Tout": 333.0, "FCp": 30.0, "h": 1.5},
        {"name": "H2", "Tin": 423.0, "Tout": 303.0, "FCp": 15.0, "h": 1.5},
    ]
    cold_streams = [
        {"name": "C1", "Tin": 293.0, "Tout": 408.0, "FCp": 20.0, "h": 1.5},
        {"name": "C2", "Tin": 353.0, "Tout": 413.0, "FCp": 40.0, "h": 1.5},
    ]
    utilities = {
        "hot": {"Tin": 450.0, "Tout": 450.0, "h": 3.0, "name": "Steam"},
        "cold": {"Tin": 293.0, "Tout": 313.0, "h": 3.0, "name": "CW"},
    }
    # Cost parameters following Yee & Grossmann (1990)
    # NOTE: Original Cf=0. We use Cf=100 to avoid spurious matches (z=1, q≈0).
    # With Cf=0 the solver activates ALL possible matches. Using Cf≥100
    # yields the realistic 3-4 exchanger topology; see INSTRUCCIONES §"Problemas conocidos".
    costs = {
        "Cf": 100.0,        # Fixed cost per exchanger [$/yr] (Cf_min to avoid inflation)
        "Ca": 1200.0,       # Area cost coefficient [$/m^2/yr] with beta=1
        "beta": 1.0,        # Area cost exponent (linear for MILP)
        "Chu": 80.0,        # Hot utility cost [$/kW-yr]
        "Ccu": 20.0,        # Cold utility cost [$/kW-yr]
    }
    U_global = 0.5  # Overall HTC [kW/(m^2·K)]
    nH = len(hot_streams)
    nC = len(cold_streams)
    K = max(nH, nC)

    # Uncertain parameters: Tin_h, Tin_c, FCp_h, FCp_c
    # Nominal values and relative std for synthetic data
    uncertain_params = {
        "Tin_h": [s["Tin"] for s in hot_streams],
        "Tin_c": [s["Tin"] for s in cold_streams],
        "FCp_h": [s["FCp"] for s in hot_streams],
        "FCp_c": [s["FCp"] for s in cold_streams],
        "rel_std_T": 0.03,   # 3% std for temperatures
        "rel_std_FCp": 0.05, # 5% std for heat capacity rates
    }

    return {
        "name": "Yee-Grossmann 2H2C",
        "short_name": "2H2C",
        "hot_streams": hot_streams,
        "cold_streams": cold_streams,
        "utilities": utilities,
        "costs": costs,
        "DTmin": 10.0,
        "K": K,
        "U": U_global,
        "nH": nH,
        "nC": nC,
        "uncertain_params": uncertain_params,
    }


def case_bjork_westerlund_3h3c():
    """
    Adapted from Björk & Westerlund (2002): 3 hot / 3 cold.
    Reference: Comput. Chem. Eng. 26(11), 1581-1593, doi:10.1016/S0098-1354(02)00129-1.
    CORREGIDO 2026-07-30: la cita anterior decia 26(1), 1-10, que no existe. Verificado
    en Crossref listando todo Bjork-Westerlund en esa revista entre 2001 y 2003.
    """
    hot_streams = [
        {"name": "H1", "Tin": 500.0, "Tout": 340.0, "FCp": 6.0,  "h": 1.0},
        {"name": "H2", "Tin": 480.0, "Tout": 350.0, "FCp": 4.0,  "h": 1.0},
        {"name": "H3", "Tin": 460.0, "Tout": 310.0, "FCp": 6.0,  "h": 1.0},
    ]
    cold_streams = [
        {"name": "C1", "Tin": 290.0, "Tout": 420.0, "FCp": 7.5,  "h": 1.0},
        {"name": "C2", "Tin": 310.0, "Tout": 440.0, "FCp": 5.0,  "h": 1.0},
        {"name": "C3", "Tin": 350.0, "Tout": 500.0, "FCp": 3.0,  "h": 1.0},
    ]
    utilities = {
        "hot": {"Tin": 520.0, "Tout": 520.0, "h": 2.0, "name": "Steam"},
        "cold": {"Tin": 288.0, "Tout": 308.0, "h": 2.0, "name": "CW"},
    }
    costs = {
        "Cf": 5500.0,
        "Ca": 150.0,
        "beta": 1.0,
        "Chu": 110.0,
        "Ccu": 10.0,
    }
    U_global = 0.5
    nH = len(hot_streams)
    nC = len(cold_streams)
    K = max(nH, nC)

    uncertain_params = {
        "Tin_h": [s["Tin"] for s in hot_streams],
        "Tin_c": [s["Tin"] for s in cold_streams],
        "FCp_h": [s["FCp"] for s in hot_streams],
        "FCp_c": [s["FCp"] for s in cold_streams],
        "rel_std_T": 0.03,
        "rel_std_FCp": 0.05,
    }

    return {
        "name": "Bjork-Westerlund 3H3C",
        "short_name": "3H3C",
        "hot_streams": hot_streams,
        "cold_streams": cold_streams,
        "utilities": utilities,
        "costs": costs,
        "DTmin": 10.0,
        "K": K,
        "U": U_global,
        "nH": nH,
        "nC": nC,
        "uncertain_params": uncertain_params,
    }


def case_large_5h5c():
    """
    Large benchmark: 5 hot / 5 cold.
    Adapted from Pho & Lapidus (1973), extended by Chen et al. (2019).
    """
    hot_streams = [
        {"name": "H1", "Tin": 500.0, "Tout": 350.0, "FCp": 10.0, "h": 0.8},
        {"name": "H2", "Tin": 480.0, "Tout": 380.0, "FCp": 20.0, "h": 0.8},
        {"name": "H3", "Tin": 460.0, "Tout": 360.0, "FCp": 15.0, "h": 0.8},
        {"name": "H4", "Tin": 380.0, "Tout": 310.0, "FCp": 30.0, "h": 0.8},
        {"name": "H5", "Tin": 550.0, "Tout": 400.0, "FCp":  8.0, "h": 0.8},
    ]
    cold_streams = [
        {"name": "C1", "Tin": 290.0, "Tout": 400.0, "FCp": 12.0, "h": 0.8},
        {"name": "C2", "Tin": 300.0, "Tout": 450.0, "FCp":  8.0, "h": 0.8},
        {"name": "C3", "Tin": 320.0, "Tout": 500.0, "FCp": 10.0, "h": 0.8},
        {"name": "C4", "Tin": 350.0, "Tout": 420.0, "FCp": 20.0, "h": 0.8},
        {"name": "C5", "Tin": 280.0, "Tout": 380.0, "FCp": 25.0, "h": 0.8},
    ]
    utilities = {
        "hot": {"Tin": 560.0, "Tout": 560.0, "h": 2.0, "name": "HP_Steam"},
        "cold": {"Tin": 283.0, "Tout": 303.0, "h": 2.0, "name": "CW"},
    }
    costs = {
        "Cf": 8000.0,
        "Ca": 120.0,
        "beta": 1.0,
        "Chu": 120.0,
        "Ccu": 15.0,
    }
    U_global = 0.4
    nH = len(hot_streams)
    nC = len(cold_streams)
    # K=3 keeps model tractable for HiGHS; sufficient for this temperature range
    K = 3

    uncertain_params = {
        "Tin_h": [s["Tin"] for s in hot_streams],
        "Tin_c": [s["Tin"] for s in cold_streams],
        "FCp_h": [s["FCp"] for s in hot_streams],
        "FCp_c": [s["FCp"] for s in cold_streams],
        "rel_std_T": 0.03,
        "rel_std_FCp": 0.05,
    }

    return {
        "name": "Large 5H5C",
        "short_name": "5H5C",
        "hot_streams": hot_streams,
        "cold_streams": cold_streams,
        "utilities": utilities,
        "costs": costs,
        "DTmin": 10.0,
        "K": K,
        "U": U_global,
        "nH": nH,
        "nC": nC,
        "uncertain_params": uncertain_params,
    }


ALL_CASES = {
    "2H2C": case_yee_grossmann_2h2c,
    "3H3C": case_bjork_westerlund_3h3c,
    "5H5C": case_large_5h5c,
}


def get_case(name):
    """Get a case study by short name."""
    if name not in ALL_CASES:
        raise ValueError(f"Unknown case '{name}'. Available: {list(ALL_CASES.keys())}")
    return ALL_CASES[name]()
