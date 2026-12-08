"""Single-stage vapour-compression heat pump with optional IHX and expander.

States (per kg refrigerant)::

    evap_out --[IHX cold]--> comp_in --[compressor]--> comp_out --[condenser]--> cond_out
        ^                                                                          |
        |                                                                   [IHX hot side]
        +-------- evap_in <--[valve or expander]-- ihx_hot_out <-------------------+

* IHX (internal heat exchanger / suction-gas heat exchanger) is the standard way to
  secure suction superheat for the overhanging HTHP fluids (R1233zd(E), R1336mzz(Z),
  pentane): set ``ihx_effectiveness`` > 0 (vapour-side effectiveness).
* ``expander_eta`` > 0 replaces the throttle by a work-recovering expander.
* If the sink is too hot for condensation the cycle runs transcritical automatically
  (gas cooler, optimal high pressure).
"""
from __future__ import annotations

from ..base import Evaluation, Topology, register
from ..components import compress, expand, h_superheated


@register("single_stage")
class SingleStage(Topology):
    OPTIONS = {
        "ihx_effectiveness": (0.0, "vapour-side effectiveness of the suction-gas IHX (0 = no IHX)"),
        "expander_eta": (0.0, "isentropic efficiency of a work-recovery expander (0 = throttle)"),
    }

    def evaluate(self, p_lo: float, p_hi: float, n: int | None = None) -> Evaluation:
        f, s = self.fluid, self.spec
        p_c_out = self.p_cond_out(p_hi)
        p_e_in = self.p_evap_in(p_lo)
        h1 = h_superheated(f, p_lo, s.dT_superheat)
        h3 = self.h_heat_rejection_out(p_hi)
        points = {"evap_out": (p_lo, h1)}
        internal = {}
        eps = self.o["ihx_effectiveness"]
        h1p, h3p = h1, h3
        if eps > 0:
            T1 = f.T_ph(p_lo, h1)
            T3 = f.T_ph(p_c_out, h3)
            if T3 > T1:
                h1p = f.h_pT(p_lo, T1 + eps * (T3 - T1))
                h3p = h3 - (h1p - h1)
                internal["ihx"] = ((p_c_out, h3p, p_c_out, h3), (p_lo, h1, p_lo, h1p), 1.0, 1.0)
            points["comp_in"] = (p_lo, h1p)
        comp = compress(f, p_lo, h1p, p_hi, s.compressor)
        points["comp_out"] = (p_hi, comp.h_out)
        points["cond_out"] = (p_c_out, h3)
        if eps > 0:
            points["ihx_hot_out"] = (p_c_out, h3p)
        w_exp = 0.0
        if self.o["expander_eta"] > 0:
            e = expand(f, p_c_out, h3p, p_e_in, self.o["expander_eta"])
            h4, w_exp = e.h_out, e.w_out
        else:
            h4 = h3p
        points["evap_in"] = (p_e_in, h4)
        return Evaluation(p_lo, p_hi, points, cond=(p_c_out, h3, p_hi, comp.h_out), evap=(p_e_in, h4, p_lo, h1),
                          m_evap=1.0, compressions={"comp": (comp, 1.0)}, w_exp=w_exp, internal_hx=internal)
