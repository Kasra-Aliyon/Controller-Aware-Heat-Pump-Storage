"""Steam-side topologies: open mechanical vapour recompression (MVR) and the
closed-cycle heat pump + MVR hybrid used for steam above ~150 C.

``mvr``     Waste heat evaporates water at a low pressure; the vapour is compressed in
            ``n_stages`` with liquid-water injection (desuperheating) between stages
            and delivered as steam to the ``SteamGeneration`` sink.
``hp_mvr``  A closed single-stage heat pump generates low-pressure steam, which an MVR
            stage(s) lifts to the required pressure (steam-generating heat pump with
            steam compression, cf. L0027 and the HTHP reviews L0010/L0012).

Accounting (both): all water enters at the sink feed state (``sink.T_feed``) and leaves
as delivered steam, so the useful heat is ``Q_sink = m_steam (h_steam - h_feed)`` and the
energy balance Q_source + W_shaft = Q_sink closes exactly. In ``mvr`` the feed water is
throttled into the evaporator; if it is hotter than the evaporation temperature it partly
flashes on entry (the source then only supplies the remaining evaporation heat).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..base import CycleResult, Infeasible, Topology, feasibility_score, register
from ..components import compress
from ..hx import analyse, stream_vs_refrigerant
from ..streams import SteamGeneration
from .single_stage import SingleStage

K = 273.15


@dataclass
class _MVRLine:
    """Result of compressing 1 kg/s of saturated steam from p_in to p_out with injection."""

    m_out: float
    h_out: float
    w_shaft: float
    stages: list
    m_inj: list
    points: dict


def mvr_line(fluid, p_in, p_out, n_stages, compressor, h_inj, dT_inj_sh, final_superheat, inject_final=True):
    """Compress saturated vapour in equal-pressure-ratio stages with water injection after each stage."""
    PR = (p_out / p_in) ** (1.0 / n_stages)
    m, h = 1.0, fluid.h_pQ(p_in, 1.0)
    p = p_in
    w, stages, inj, pts = 0.0, [], [], {"mvr_in": (p_in, h)}
    for k in range(n_stages):
        p_next = p * PR if k < n_stages - 1 else p_out
        c = compress(fluid, p, h, p_next, compressor)
        w += m * c.w_shaft
        stages.append((c, m))
        h = c.h_out
        pts[f"stage{k + 1}_out"] = (p_next, h)
        last = k == n_stages - 1
        sh = final_superheat if last else dT_inj_sh
        if (not last) or inject_final:
            T_sat = fluid.T_sat(p_next)
            h_t = fluid.h_pT(p_next, T_sat + sh) if sh > 0 else fluid.h_pQ(p_next, 1.0)
            if h > h_t:
                mi = m * (h - h_t) / (h_t - h_inj)
                inj.append(mi)
                m += mi
                h = h_t
                pts[f"stage{k + 1}_desup"] = (p_next, h)
            else:
                inj.append(0.0)
        p = p_next
    return _MVRLine(m, h, w, stages, inj, pts)


class _SteamTopology(Topology):
    def evaluate(self, p_lo, p_hi, n=None):  # pragma: no cover - own solver
        raise NotImplementedError

    def _check_sink(self):
        if not isinstance(self.spec.sink, SteamGeneration):
            raise ValueError(f"{self.name} requires a SteamGeneration sink")

    def _constraints(self, comps):
        L = self.spec.limits
        return {"T_dis": L.T_dis_max - max(c["T_out"] for c in comps.values()),
                "p_max": (L.p_max - max(c["p_out"] for c in comps.values())) / 1e5,
                "p_min": (min(c["p_in"] for c in comps.values()) - L.p_min) / 1e5,
                "PR": L.PR_max - max(c["PR"] for c in comps.values()),
                "wet_compression": min(c["min_superheat"] for c in comps.values()) - L.superheat_comp_min}

    @staticmethod
    def _comp_dict(c, m):
        V = m / c.rho_in
        return {"PR": c.PR, "eta_is": c.eta_is, "eta_vol": c.eta_vol, "T_out": c.T_out, "T_in": c.T_in, "V_suc": V,
                "V_swept": V / max(c.eta_vol, 1e-6), "W_shaft": m * c.w_shaft, "min_superheat": c.min_superheat,
                "m": m, "p_in": c.p_in, "p_out": c.p_out}


@register("mvr")
class OpenMVR(_SteamTopology):
    OPTIONS = {
        "n_stages": (2, "number of compression stages (equal pressure ratio)"),
        "dT_inj_sh": (5.0, "superheat left after inter-stage water injection [K]"),
        "inject_final": (True, "desuperheat the delivered steam to sink.superheat by injection"),
    }

    def solve(self):
        t0 = time.perf_counter()
        self._check_sink()
        s, f, o, n = self.spec, self.fluid, self.o, self.spec.n_profile
        if f.name != "Water":
            raise ValueError("mvr works with water as working fluid")
        snk: SteamGeneration = s.sink
        p_out = snk.p_steam
        h_feed_out = snk.h_cold

        h_feed = snk.h_cold                   # feed water at the sink pressure

        def evap_path(p):
            # feed water is throttled into the evaporator (isenthalpic): subcooled liquid, or a
            # flashing two-phase mixture if the feed is hotter than the evaporation temperature
            return h_feed, f.h_pQ(p, 1.0)

        def g(p):
            h0, h1 = evap_path(p)
            fr, T_ref, T_src, _ = stream_vs_refrigerant(f, (p, h0, p, h1), s.source, n)
            return float(np.min(T_src - T_ref)) - s.dT_pinch_evap

        lo = f.p_sat(max(s.source.T_cold_end - 80.0, 274.0))
        hi = f.p_sat(s.source.T_hot_end - s.dT_pinch_evap - 0.01)
        if g(lo) < 0:
            raise Infeasible("evaporator pinch not satisfiable")
        p_in = hi if g(hi) >= 0 else brentq(g, lo, hi, xtol=1.0)
        if p_in >= p_out:
            raise Infeasible("source is hot enough to deliver the steam directly")
        h_inj = f.h_pT(p_out, snk.T_feed)
        line = mvr_line(f, p_in, p_out, int(o["n_stages"]), s.compressor, h_inj, o["dT_inj_sh"], snk.superheat,
                        o["inject_final"])
        q_unit = line.m_out * (line.h_out - h_feed_out)          # useful heat per kg evaporated
        scale = s.Q_sink / q_unit
        h_e0, h_e1 = evap_path(p_in)
        Q_src = scale * (h_e1 - h_e0)
        W_shaft = scale * line.w_shaft
        W_el = W_shaft / s.compressor.eta_el
        COP = s.Q_sink / W_el
        fr, T_ref, T_src, z = stream_vs_refrigerant(f, (p_in, h_e0, p_in, h_e1), s.source, n, with_zones=True)
        hx = {"evap": analyse("evap", Q_src, fr, T_src, T_ref, z)}
        comps = {f"stage{k + 1}": self._comp_dict(c, scale * m) for k, (c, m) in enumerate(line.stages)}
        states = {k: f.ph(p, h) for k, (p, h) in line.points.items()}
        T0, T_sm, T_om = s.T0, snk.T_mean, s.source.T_mean
        Ex_sink, Ex_src = s.Q_sink * (1 - T0 / T_sm), Q_src * (1 - T0 / T_om)
        total = W_el - (Ex_sink - Ex_src)
        exd = {"motor": W_el - W_shaft, "total": total}
        exd["other"] = total - exd["motor"]
        m_dot = {"steam_evap": scale, "steam_out": scale * line.m_out, "injection": scale * sum(line.m_inj),
                 "source": s.source.mass_flow(Q_src), "sink": scale * line.m_out}
        res = CycleResult("mvr", "Water", COP, s.Q_sink, Q_src, W_el, W_shaft, 0.0, p_in, p_out, states, m_dot, hx,
                          comps, T_sm / (T_sm - T_om), COP / (T_sm / (T_sm - T_om)), (Ex_sink - Ex_src) / W_el, exd,
                          self._constraints(comps), False, {"n_stages": int(o["n_stages"]), "T_evap": f.T_sat(p_in)})
        res.solve_time = time.perf_counter() - t0
        return res


@register("hp_mvr")
class HeatPumpPlusMVR(_SteamTopology):
    OPTIONS = {
        "T_steam_mid": (None, "saturation temperature of the steam produced by the closed HP [K]; None = optimise"),
        "n_stages_mvr": (1, "MVR stages after the heat pump"),
        "dT_inj_sh": (5.0, "superheat left after inter-stage water injection [K]"),
        "ihx_effectiveness": (0.0, "IHX effectiveness in the closed heat pump"),
        "n_grid": (6, "coarse grid points for optimising T_steam_mid"),
        "optimise_feasible": (True, "optimise COP only over designs that satisfy all limits"),
    }

    def _at(self, T_mid):
        s, o = self.spec, self.o
        snk: SteamGeneration = s.sink
        w = SteamGeneration(T_sat=T_mid, T_feed=snk.T_feed) if snk.T_feed < T_mid - 1 else None
        if w is None:
            raise Infeasible("intermediate steam temperature below feed temperature")
        water = w._f
        p_mid = w.p_steam
        h_inj = water.h_pT(snk.p_steam, snk.T_feed)
        line = mvr_line(water, p_mid, snk.p_steam, int(o["n_stages_mvr"]), s.compressor, h_inj, o["dT_inj_sh"],
                        snk.superheat, True)
        h_feed_mid = water.h_pT(p_mid, snk.T_feed)
        q_hp_unit = water.h_pQ(p_mid, 1.0) - h_feed_mid     # per kg steam generated by the HP
        # injection water is heated by compression, so Q_sink = m_out (h_out - h_feed)
        q_unit = line.m_out * (line.h_out - snk.h_cold)
        scale = s.Q_sink / q_unit
        hp = SingleStage(replace(s, sink=w, Q_sink=scale * q_hp_unit,
                                 options={"ihx_effectiveness": o["ihx_effectiveness"]}))
        res_hp = hp.solve()
        W_mvr = scale * line.w_shaft
        return res_hp, line, scale, W_mvr, w

    def _score(self, T_mid):
        """COP if all constraints hold, otherwise minus the total constraint violation."""
        try:
            res = self._assemble(T_mid)
        except Exception:
            return -1e6
        return feasibility_score(res, self.o["optimise_feasible"])

    def solve(self):
        t0 = time.perf_counter()
        self._check_sink()
        s, o = self.spec, self.o
        snk: SteamGeneration = s.sink
        if o["T_steam_mid"] is not None:
            T_mid = float(o["T_steam_mid"])
        else:
            lo = max(snk.T_feed + 2.0, s.source.T_hot_end + 2.0)
            hi = snk.T_sat - 2.0
            if hi <= lo:
                raise Infeasible("no room for an MVR stage between HP steam and target steam")
            grid = np.linspace(lo, hi, int(o["n_grid"]))
            scores = [self._score(T) for T in grid]
            i = int(np.argmax(scores))
            if scores[i] <= -1e6:
                raise Infeasible("hp_mvr could not be solved on the whole grid")
            a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            r = minimize_scalar(lambda T: -self._score(T), bounds=(a, b), method="bounded", options={"xatol": 0.3})
            T_mid = float(r.x) if -r.fun >= scores[i] else float(grid[i])
        res = self._assemble(T_mid)
        res.solve_time = time.perf_counter() - t0
        return res

    def _assemble(self, T_mid):
        s, o = self.spec, self.o
        snk: SteamGeneration = s.sink
        hp, line, scale, W_mvr, w = self._at(T_mid)
        eta_el = s.compressor.eta_el
        W_el = hp.W_el + W_mvr / eta_el
        COP = s.Q_sink / W_el
        water = w._f
        comps = dict(hp.compressors)
        for k, (c, m) in enumerate(line.stages):
            comps[f"mvr{k + 1}"] = self._comp_dict(c, scale * m)
        states = dict(hp.states)
        states.update({k: water.ph(p, h) for k, (p, h) in line.points.items()})
        cons = dict(hp.constraints)
        mv = self._constraints({k: v for k, v in comps.items() if k.startswith("mvr")})
        cons.update({f"mvr_{k}": v for k, v in mv.items()})
        T0, T_sm, T_om = s.T0, snk.T_mean, s.source.T_mean
        Ex_sink, Ex_src = s.Q_sink * (1 - T0 / T_sm), hp.Q_source * (1 - T0 / T_om)
        total = W_el - (Ex_sink - Ex_src)
        exd = {"cond": hp.exergy_destruction["cond"], "evap": hp.exergy_destruction["evap"],
               "motor": hp.exergy_destruction["motor"] + W_mvr / eta_el - W_mvr, "total": total}
        exd["compression_expansion_other"] = total - exd["cond"] - exd["evap"] - exd["motor"]
        m_dot = dict(hp.m_dot)
        m_dot.update({"steam_mid": scale, "steam_out": scale * line.m_out, "injection": scale * sum(line.m_inj)})
        COP_L = T_sm / (T_sm - T_om)
        extra = {"T_steam_mid": T_mid, "p_steam_mid": w.p_steam, "COP_hp": hp.COP,
                 "W_mvr_share": (W_mvr / eta_el) / W_el}
        return CycleResult("hp_mvr", hp.fluid, COP, s.Q_sink, hp.Q_source, W_el, hp.W_shaft + W_mvr, hp.W_exp,
                           hp.p_lo, hp.p_hi, states, m_dot, dict(hp.hx), comps, COP_L, COP / COP_L,
                           (Ex_sink - Ex_src) / W_el, exd, cons, hp.transcritical, extra)
