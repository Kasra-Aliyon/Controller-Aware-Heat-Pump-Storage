"""Two-cycle cascade heat pump.

The low-temperature (LT) cycle absorbs heat from the source and rejects it in the
cascade heat exchanger to the evaporating refrigerant of the high-temperature (HT)
cycle, which supplies the sink. Each cycle is a single-stage cycle (optional IHX).

The intermediate temperature ``T_int`` (HT evaporation saturation temperature) is
either fixed or optimised for maximum COP. Cascades are the usual answer to very
large temperature lifts and allow e.g. an HFO/HC low stage with a high-critical-
temperature fluid (R1233zd(E), R1336mzz(Z), pentane, water) in the high stage.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np
from scipy.optimize import minimize_scalar

from ..base import CycleResult, Infeasible, Topology, feasibility_score, register
from ..compressor import make_compressor
from ..streams import FluidPathStream
from .single_stage import SingleStage

K = 273.15


@register("cascade")
class Cascade(Topology):
    OPTIONS = {
        "fluid_lt": ("R1234ze(E)", "fluid of the low-temperature cycle (spec.fluid is the high-temperature fluid)"),
        "T_int": (None, "HT evaporation saturation temperature [K]; None = optimise for COP"),
        "dT_cascade": (5.0, "pinch in the cascade heat exchanger [K]"),
        "ihx_effectiveness_lt": (0.0, "IHX effectiveness, LT cycle"),
        "ihx_effectiveness_ht": (0.0, "IHX effectiveness, HT cycle"),
        "dT_superheat_ht": (None, "HT evaporator superheat [K] (default spec.dT_superheat)"),
        "compressor_lt": (None, "compressor model dict for the LT cycle (default: same as HT)"),
        "n_grid": (7, "coarse grid points before refining T_int"),
        "optimise_feasible": (True, "optimise COP only over designs that satisfy all limits"),
    }

    def evaluate(self, p_lo, p_hi, n=None):  # pragma: no cover - cascade has its own solver
        raise NotImplementedError

    # ------------------------------------------------------------------
    def _solve_at(self, T_int: float):
        s, o, n = self.spec, self.o, self.spec.n_profile
        sh_ht = s.dT_superheat if o["dT_superheat_ht"] is None else o["dT_superheat_ht"]
        ht = SingleStage(replace(s, options={"ihx_effectiveness": o["ihx_effectiveness_ht"]}, dT_superheat=sh_ht,
                                 dp_evap=0.0))
        if T_int >= ht.fluid.T_crit - 1.0:
            raise Infeasible("intermediate temperature above HT critical temperature")
        p_int = ht.fluid.p_sat(T_int)
        p_hi_ht, tc_ht = ht._solve_p_hi(p_int, n)
        ev_ht = ht.evaluate(p_int, p_hi_ht, n)
        casc = FluidPathStream(ht.fluid.name, p_int, ev_ht.evap[1], ev_ht.evap[3], role="sink", backend=s.backend)
        comp_lt = make_compressor(o["compressor_lt"]) if o["compressor_lt"] else s.compressor
        lt = SingleStage(replace(s, fluid=o["fluid_lt"], sink=casc, dT_pinch_cond=o["dT_cascade"], dp_cond=0.0,
                                 options={"ihx_effectiveness": o["ihx_effectiveness_lt"]}, compressor=comp_lt))
        p_lo_lt, p_hi_lt, tc_lt = lt.solve_pressures(n)
        ev_lt = lt.evaluate(p_lo_lt, p_hi_lt, n)
        res_ht = ht.finalize(ev_ht, tc_ht)
        lt.spec = replace(lt.spec, Q_sink=res_ht.Q_source)
        res_lt = lt.finalize(ev_lt, tc_lt)
        return res_ht, res_lt

    def _score(self, T_int):
        try:
            ht, lt = self._solve_at(T_int)
            return feasibility_score(self._merge(ht, lt, T_int), self.o["optimise_feasible"])
        except Exception:
            return -1e6

    def solve(self) -> CycleResult:
        t0 = time.perf_counter()
        s, o = self.spec, self.o
        if o["T_int"] is not None:
            T_int = float(o["T_int"])
        else:
            fl_lt = SingleStage(replace(s, fluid=o["fluid_lt"], options={})).fluid
            lo = s.source.T_cold_end + 2.0
            hi = min(s.sink.T_cold_end, fl_lt.T_crit - o["dT_cascade"] - 3.0, self.fluid.T_crit - 5.0)
            if hi <= lo + 1.0:
                raise Infeasible("no admissible intermediate temperature for the cascade")
            grid = np.linspace(lo, hi, int(o["n_grid"]))
            scores = [self._score(T) for T in grid]
            i = int(np.argmax(scores))
            if scores[i] <= -1e6:
                raise Infeasible("cascade could not be solved for any intermediate temperature tried")
            a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            r = minimize_scalar(lambda T: -self._score(T), bounds=(a, b), method="bounded", options={"xatol": 0.2})
            T_int = float(r.x) if -r.fun >= scores[i] else float(grid[i])
        ht, lt = self._solve_at(T_int)
        res = self._merge(ht, lt, T_int)
        res.solve_time = time.perf_counter() - t0
        return res

    def _merge(self, ht: CycleResult, lt: CycleResult, T_int: float) -> CycleResult:
        s = self.spec
        W_el = ht.W_el + lt.W_el
        W_shaft = ht.W_shaft + lt.W_shaft
        COP = s.Q_sink / W_el
        states = {**{f"ht_{k}": v for k, v in ht.states.items()}, **{f"lt_{k}": v for k, v in lt.states.items()}}
        hx = {"cond": ht.hx["cond"], "cascade": lt.hx["cond"], "evap": lt.hx["evap"]}
        hx["cascade"].name = "cascade"
        for k, v in ht.hx.items():
            if k not in ("cond", "evap"):
                v.name = f"ht_{k}"
                hx[f"ht_{k}"] = v
        for k, v in lt.hx.items():
            if k not in ("cond", "evap"):
                v.name = f"lt_{k}"
                hx[f"lt_{k}"] = v
        comps = {f"ht_{k}": v for k, v in ht.compressors.items()}
        comps.update({f"lt_{k}": v for k, v in lt.compressors.items()})
        cons = {f"ht_{k}": v for k, v in ht.constraints.items()}
        cons.update({f"lt_{k}": v for k, v in lt.constraints.items()})
        T0 = s.T0
        Ex_sink = s.Q_sink * (1 - T0 / s.sink.T_mean)
        Ex_src = lt.Q_source * (1 - T0 / s.source.T_mean)
        total = W_el - (Ex_sink - Ex_src)
        exd = {"cond": ht.exergy_destruction["cond"], "cascade": lt.exergy_destruction["cond"],
               "evap": lt.exergy_destruction["evap"], "motor": ht.exergy_destruction["motor"] + lt.exergy_destruction["motor"]}
        exd["compression_expansion_other"] = total - sum(exd.values())
        exd["total"] = total
        T_sm, T_om = s.sink.T_mean, s.source.T_mean
        COP_L = T_sm / (T_sm - T_om)
        m_dot = {"ref_cond": ht.m_dot["ref_cond"], "ref_evap": lt.m_dot["ref_evap"], "ref_lt": lt.m_dot["ref_cond"],
                 "ref_ht": ht.m_dot["ref_cond"], "sink": ht.m_dot["sink"], "source": lt.m_dot["source"]}
        extra = {"T_int": T_int, "p_int": ht.p_lo, "p_lo_lt": lt.p_lo, "p_hi_lt": lt.p_hi, "COP_ht": ht.COP,
                 "COP_lt": lt.Q_sink / lt.W_el}
        return CycleResult("cascade", f"{lt.fluid}/{ht.fluid}", COP, s.Q_sink, lt.Q_source, W_el, W_shaft,
                           ht.W_exp + lt.W_exp, lt.p_lo, ht.p_hi, states, m_dot, hx, comps, COP_L, COP / COP_L,
                           (Ex_sink - Ex_src) / W_el, exd, cons, ht.transcritical or lt.transcritical, extra)
