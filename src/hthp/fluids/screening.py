"""Working-fluid screening for a given sink/source duty.

Runs the cycle engine for every candidate fluid (and optionally several topologies)
and ranks them. Typical first step of an HTHP study: which fluids can reach the
sink temperature subcritically, with acceptable pressures, discharge temperature
and volumetric heating capacity (VHC, drives compressor size) at what COP.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .database import gwp100, info, list_fluids

DEFAULT_CANDIDATES = ["R1233zd(E)", "R1234ze(Z)", "R1336mzz(Z)", "R1336mzz(E)", "R245fa", "R600", "R601", "R601a",
                      "Water", "Ammonia", "R1234ze(E)", "CO2", "Cyclopentane", "Novec649", "R365mfc", "DimethylEther"]


def _one(args):
    from ..api import simulate_flat
    params, with_cost = args
    return simulate_flat(params, with_cost=with_cost)


def screen(base_params: dict, fluids: list[str] | None = None, topologies: list[str] | None = None,
           with_cost: bool = False, workers: int = 1) -> pd.DataFrame:
    """Evaluate ``base_params`` for each fluid x topology; returns a ranked DataFrame.

    ``base_params`` uses the flat keys of :func:`hthp.api.simulate_flat` (deg C, bar, kW).
    """
    fluids = fluids or DEFAULT_CANDIDATES
    topologies = topologies or [base_params.get("topology", "single_stage")]
    jobs = [({**base_params, "fluid": f, "topology": t}, with_cost) for f in fluids for t in topologies]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_one, jobs))
    else:
        rows = [_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    df["fluid"] = df["in_fluid"]
    df["topology"] = df["in_topology"]
    df["GWP100"] = [gwp100(f) for f in df["fluid"]]
    df["safety"] = [info(f).safety for f in df["fluid"]]
    cols = ["fluid", "topology", "status", "COP", "feasible", "p_lo", "p_hi", "T_dis_max", "VHC", "eta_II",
            "GWP100", "safety", "message"]
    if with_cost:
        cols.insert(5, "TCI_spec")
    for c in cols:
        if c not in df:
            df[c] = None
    df = df[cols].copy()
    df["p_lo"] = df["p_lo"] / 1e5
    df["p_hi"] = df["p_hi"] / 1e5
    df["T_dis_max"] = df["T_dis_max"] - 273.15
    df["VHC"] = df["VHC"] / 1e3      # kJ/m3
    df = df.rename(columns={"p_lo": "p_lo_bar", "p_hi": "p_hi_bar", "T_dis_max": "T_dis_C", "VHC": "VHC_kJm3"})
    return df.sort_values(["status", "feasible", "COP"], ascending=[True, False, False]).reset_index(drop=True)
