"""Reversed (inverse) Brayton cycle heat pump with recuperator.

Gas cycle (air, N2, Ar, He): compressor -> sink heat exchanger -> recuperator (hot
side) -> expander -> source heat exchanger -> recuperator (cold side) -> compressor.
No phase change, so very high sink temperatures (> 200 C) are reachable and large
sink glides are matched well; expander work is recovered on the shaft.
Studied for high-temperature industrial heat e.g. in the DLR Brayton work (L0286).

The pressure ratio is the free design variable: by default the smallest ratio
that satisfies both pinches is found and then the COP is maximised above it.
"""
from __future__ import annotations

import time

from scipy.optimize import brentq, minimize_scalar

from ...fluids.properties import PropertyError
from ..base import Evaluation, Infeasible, Topology, register
from ..components import compress, expand


@register("brayton")
class ReversedBrayton(Topology):
    OPTIONS = {
        "p_low": (5e5, "compressor inlet pressure [Pa] (sets density / machine size, little COP effect)"),
        "PR": (None, "pressure ratio; None = optimise"),
        "recuperator_effectiveness": (0.85, "recuperator effectiveness (0 = no recuperator)"),
        "expander_eta": (0.85, "isentropic efficiency of the expander"),
        "PR_max_search": (40.0, "upper bound of the pressure-ratio search"),
    }

    def evaluate(self, p_lo, p_hi, n=None) -> Evaluation:
        f, s, o = self.fluid, self.spec, self.o
        T3 = s.sink.T_cold_end + s.dT_pinch_cond
        T6 = s.source.T_hot_end - s.dT_pinch_evap
        h3 = f.h_pT(p_hi, T3)
        h6 = f.h_pT(p_lo, T6)
        eps = o["recuperator_effectiveness"]
        if eps > 0 and T3 > T6:
            h1 = f.h_pT(p_lo, T6 + eps * (T3 - T6))
            h4 = h3 - (h1 - h6)
        else:
            h1, h4 = h6, h3
        comp = compress(f, p_lo, h1, p_hi, s.compressor)
        ex = expand(f, p_hi, h4, p_lo, o["expander_eta"])
        pts = {"comp_in": (p_lo, h1), "comp_out": (p_hi, comp.h_out), "sink_out": (p_hi, h3),
               "rec_hot_out": (p_hi, h4), "exp_out": (p_lo, ex.h_out), "source_out": (p_lo, h6)}
        internal = {}
        if h1 > h6:
            internal["recuperator"] = ((p_hi, h4, p_hi, h3), (p_lo, h6, p_lo, h1), 1.0, 1.0)
        return Evaluation(p_lo, p_hi, pts, cond=(p_hi, h3, p_hi, comp.h_out), evap=(p_lo, ex.h_out, p_lo, h6),
                          m_evap=1.0, compressions={"comp": (comp, 1.0)}, w_exp=ex.w_out, internal_hx=internal)

    def _margin(self, PR, n):
        p_lo = self.o["p_low"]
        try:
            ev = self.evaluate(p_lo, PR * p_lo, n)
        except PropertyError:
            return -1e3
        return min(self._hx_check("cond", ev, n) - self.spec.dT_pinch_cond + 1e-4,
                   self._hx_check("evap", ev, n) - self.spec.dT_pinch_evap + 1e-4)

    def solve(self):
        t0 = time.perf_counter()
        s, o, n = self.spec, self.o, self.spec.n_profile
        p_lo = o["p_low"]
        if s.sink.T_cold_end + s.dT_pinch_cond <= s.source.T_hot_end - s.dT_pinch_evap:
            raise Infeasible("Brayton model assumes sink inlet above source inlet")
        if o["PR"] is not None:
            PR = float(o["PR"])
        else:
            hi = o["PR_max_search"]
            while self._margin(hi, n) <= -1e3 and hi > 2.0:      # property failure: shrink the bracket
                hi *= 0.7
            if self._margin(hi, n) < 0:
                raise Infeasible("pinches not satisfiable within the pressure-ratio range")
            lo = 1.05
            PR_min = lo if self._margin(lo, n) >= 0 else brentq(lambda r: self._margin(r, n), lo, hi, xtol=1e-4)

            def neg_cop(PR):
                if self._margin(PR, n) < -1e-6:
                    return 0.0
                if PR * p_lo > s.limits.p_max * 5:
                    return 0.0
                ev = self.evaluate(p_lo, PR * p_lo, n)
                eta = s.compressor.eta_el
                w = ev.w_shaft / eta - ev.w_exp * eta
                return -ev.q_cond / w if w > 0 else 0.0

            r = minimize_scalar(neg_cop, bounds=(PR_min, min(hi, 2.5 * PR_min)), method="bounded",
                                options={"xatol": 1e-3})
            PR = float(r.x) if -r.fun > -neg_cop(PR_min) else PR_min
        ev = self.evaluate(p_lo, PR * p_lo, n)
        res = self.finalize(ev, transcritical=True)   # 'transcritical' path: no saturation checks
        res.transcritical = False
        res.constraints.pop("wet_compression", None)
        res.constraints["pinch"] = self._margin(PR, n)
        res.extra["PR"] = PR
        res.solve_time = time.perf_counter() - t0
        return res
