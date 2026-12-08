"""Two-stage and parallel-compression topologies with an intermediate pressure level.

* ``two_stage_flash``      – open flash tank (economiser) between LP and HP compressor;
                             flash gas desuperheats the LP discharge.
* ``two_stage_economizer`` – closed economiser / vapour injection: part of the liquid is
                             throttled to the intermediate pressure, evaporated against the
                             main liquid (subcooling it) and injected into the HP suction.
* ``parallel_compression`` – flash tank whose vapour is compressed by an auxiliary
                             compressor directly to the high pressure (common for CO2).

The intermediate pressure is ``p_mid = p_lo * (p_hi / p_lo) ** p_mid_ratio``
(0.5 = geometric mean). With ``p_mid_mode = "optimal"`` the ratio is optimised
for maximum COP (one extra 1-D search around the full solve).
"""
from __future__ import annotations

from scipy.optimize import minimize_scalar

from ..base import Evaluation, Infeasible, Topology, register
from ..compressor import make_compressor
from ..components import compress, h_superheated, mix

_MID_OPTIONS = {
    "p_mid_ratio": (0.5, "intermediate pressure exponent: p_mid = p_lo (p_hi/p_lo)^r"),
    "p_mid_mode": ("fixed", "'fixed' (use p_mid_ratio) or 'optimal' (maximise COP)"),
    "compressor_hp": (None, "compressor model dict for the HP/auxiliary machine (default: same as main)"),
}


class _MidPressure(Topology):
    OPTIONS = dict(_MID_OPTIONS)

    def __init__(self, spec):
        super().__init__(spec)
        self.comp_hp = make_compressor(self.o["compressor_hp"]) if self.o["compressor_hp"] else spec.compressor
        self._ratio = float(self.o["p_mid_ratio"])

    def p_mid(self, p_lo, p_hi):
        pm = p_lo * (p_hi / p_lo) ** self._ratio
        if pm >= self.fluid.p_crit * 0.995:
            pm = self.fluid.p_crit * 0.995
        return pm

    def solve(self):
        if self.o["p_mid_mode"] != "optimal":
            return super().solve()

        def neg_cop(r):
            self._ratio = r
            try:
                return -super(_MidPressure, self).solve().COP
            except Exception:
                return 0.0

        res = minimize_scalar(neg_cop, bounds=(0.2, 0.8), method="bounded", options={"xatol": 0.01})
        self._ratio = float(res.x)
        out = super().solve()
        out.extra["p_mid_ratio"] = self._ratio
        return out

    def _flash(self, p_mid, h_in):
        f = self.fluid
        hl, hv = f.h_pQ(p_mid, 0.0), f.h_pQ(p_mid, 1.0)
        x = min(max((h_in - hl) / (hv - hl), 0.0), 1.0)
        return x, hl, hv


@register("two_stage_flash")
class TwoStageFlash(_MidPressure):
    def evaluate(self, p_lo, p_hi, n=None):
        f, s = self.fluid, self.spec
        pm = self.p_mid(p_lo, p_hi)
        p_c_out, p_e_in = self.p_cond_out(p_hi), self.p_evap_in(p_lo)
        h3 = self.h_heat_rejection_out(p_hi)
        x, hl, hv = self._flash(pm, h3)
        m_v, m_l = x, 1.0 - x
        h1 = h_superheated(f, p_lo, s.dT_superheat)
        if pm <= p_lo * 1.0001:
            raise Infeasible("intermediate pressure collapsed onto the low pressure")
        lp = compress(f, p_lo, h1, pm, s.compressor)
        h_mix = mix(m_l, lp.h_out, m_v, hv) if m_v > 0 else lp.h_out
        hp = compress(f, pm, h_mix, p_hi, self.comp_hp)
        pts = {"evap_out": (p_lo, h1), "lp_out": (pm, lp.h_out), "flash_in": (pm, h3), "flash_vapour": (pm, hv),
               "flash_liquid": (pm, hl), "hp_in": (pm, h_mix), "hp_out": (p_hi, hp.h_out), "cond_out": (p_c_out, h3),
               "evap_in": (p_e_in, hl)}
        ev = Evaluation(p_lo, p_hi, pts, cond=(p_c_out, h3, p_hi, hp.h_out), evap=(p_e_in, hl, p_lo, h1),
                        m_evap=m_l, compressions={"lp": (lp, m_l), "hp": (hp, 1.0)}, flows={"flash_vapour": m_v})
        ev.extra["p_mid"] = pm
        return ev


@register("two_stage_economizer")
class TwoStageEconomizer(_MidPressure):
    OPTIONS = {**_MID_OPTIONS,
               "dT_eco": (5.0, "economiser approach: main-liquid outlet minus T_sat(p_mid) [K]"),
               "inj_superheat": (0.0, "superheat of the injected vapour at the economiser outlet [K]")}

    def evaluate(self, p_lo, p_hi, n=None):
        f, s = self.fluid, self.spec
        pm = self.p_mid(p_lo, p_hi)
        p_c_out, p_e_in = self.p_cond_out(p_hi), self.p_evap_in(p_lo)
        h3 = self.h_heat_rejection_out(p_hi)
        T3 = f.T_ph(p_c_out, h3)
        T_sat_m = f.T_sat(pm)
        h10 = h_superheated(f, pm, self.o["inj_superheat"])
        T11 = T_sat_m + self.o["dT_eco"]
        if T11 < T3:
            h11 = f.h_pT(p_c_out, T11)
            y = (h3 - h11) / (h10 - h11)
        else:
            h11, y = h3, 0.0
        h1 = h_superheated(f, p_lo, s.dT_superheat)
        if pm <= p_lo * 1.0001:
            raise Infeasible("intermediate pressure collapsed onto the low pressure")
        lp = compress(f, p_lo, h1, pm, s.compressor)
        h_mix = mix(1.0 - y, lp.h_out, y, h10) if y > 0 else lp.h_out
        hp = compress(f, pm, h_mix, p_hi, self.comp_hp)
        pts = {"evap_out": (p_lo, h1), "lp_out": (pm, lp.h_out), "inj": (pm, h10), "hp_in": (pm, h_mix),
               "hp_out": (p_hi, hp.h_out), "cond_out": (p_c_out, h3), "eco_liq_out": (p_c_out, h11),
               "evap_in": (p_e_in, h11)}
        internal = {}
        if y > 0:
            internal["eco"] = ((p_c_out, h11, p_c_out, h3), (pm, h3, pm, h10), 1.0 - y, y)
        ev = Evaluation(p_lo, p_hi, pts, cond=(p_c_out, h3, p_hi, hp.h_out), evap=(p_e_in, h11, p_lo, h1),
                        m_evap=1.0 - y, compressions={"lp": (lp, 1.0 - y), "hp": (hp, 1.0)}, internal_hx=internal,
                        flows={"injection": y})
        ev.extra["p_mid"] = pm
        return ev


@register("parallel_compression")
class ParallelCompression(_MidPressure):
    def evaluate(self, p_lo, p_hi, n=None):
        f, s = self.fluid, self.spec
        pm = self.p_mid(p_lo, p_hi)
        p_c_out, p_e_in = self.p_cond_out(p_hi), self.p_evap_in(p_lo)
        h3 = self.h_heat_rejection_out(p_hi)
        x, hl, hv = self._flash(pm, h3)
        h1 = h_superheated(f, p_lo, s.dT_superheat)
        main = compress(f, p_lo, h1, p_hi, s.compressor)
        comps = {"main": (main, 1.0 - x)}
        h_dis = main.h_out
        pts = {"evap_out": (p_lo, h1), "main_out": (p_hi, main.h_out), "flash_in": (pm, h3),
               "flash_liquid": (pm, hl), "cond_out": (p_c_out, h3), "evap_in": (p_e_in, hl)}
        if x > 1e-9:
            aux = compress(f, pm, hv, p_hi, self.comp_hp)
            comps["aux"] = (aux, x)
            h_dis = mix(1.0 - x, main.h_out, x, aux.h_out)
            pts.update({"flash_vapour": (pm, hv), "aux_out": (p_hi, aux.h_out)})
        pts["cond_in"] = (p_hi, h_dis)
        ev = Evaluation(p_lo, p_hi, pts, cond=(p_c_out, h3, p_hi, h_dis), evap=(p_e_in, hl, p_lo, h1),
                        m_evap=1.0 - x, compressions=comps, flows={"flash_vapour": x})
        ev.extra["p_mid"] = pm
        return ev
