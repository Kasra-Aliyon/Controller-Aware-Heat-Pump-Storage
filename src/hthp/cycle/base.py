"""Common machinery for all vapour-compression topologies.

A topology only has to implement :meth:`Topology.evaluate`, i.e. compute every
state of the cycle for a *given* pair of pressures (evaporator outlet ``p_lo``,
compressor discharge ``p_hi``) per kg of refrigerant through the condenser.
The generic driver here then

1. finds ``p_hi`` such that the condenser (or gas cooler) meets the pinch
   ``dT_pinch_cond`` against the sink profile,
2. finds ``p_lo`` such that the evaporator meets ``dT_pinch_evap`` against the
   source profile,
3. alternates 1-2 until both pressures are converged (they are only weakly coupled
   through the IHX / economiser / flash tank),
4. scales everything to the requested heat duty and computes performance,
   UA values, exergy destruction and constraint margins.

Above the critical point the heat-rejection side automatically switches to a
gas cooler (transcritical operation) and the high pressure becomes a free
variable chosen to maximise COP subject to the pinch.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
import math
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..fluids.properties import Fluid, PropertyError, State, get_fluid
from .compressor import CompressorModel, make_compressor
from .components import CompressionResult
from .hx import HXResult, analyse, refrigerant_profile, refrigerant_vs_refrigerant, stream_vs_refrigerant
from .streams import HeatStream, ConstantTemperature

K = 273.15


class Infeasible(Exception):
    """Raised when no physically consistent operating point exists for the specification."""


@dataclass
class Limits:
    """Technical limits. They are *reported* as constraint margins (>= 0 means satisfied);
    the cycle is still solved when violated so surrogates can learn the margins."""

    T_dis_max: float = 200.0 + K        # max compressor discharge temperature [K]
    p_max: float = 40e5                 # max high-side pressure [Pa]
    p_min: float = 0.0                  # min low-side pressure [Pa] (e.g. 1e5 to avoid vacuum)
    PR_max: float = 10.0                # max pressure ratio per compression stage
    superheat_comp_min: float = 0.0     # min superheat along the compression path [K]
    dT_crit_margin: float = 3.0         # condensing temperature must stay this far below T_crit [K]
    dT_internal_min: float = 0.0        # min temperature difference in internal HX (IHX, economiser) [K]


@dataclass
class CycleSpec:
    """Everything needed to solve one design point."""

    fluid: str
    sink: HeatStream
    source: HeatStream
    Q_sink: float = 1.0e6               # heating duty [W]
    dT_pinch_cond: float = 5.0          # [K]
    dT_pinch_evap: float = 5.0          # [K]
    dT_superheat: float = 5.0           # evaporator outlet superheat [K]
    dT_subcool: float = 2.0             # condenser outlet subcooling [K]
    compressor: CompressorModel = field(default_factory=lambda: make_compressor(None))
    dp_cond: float = 0.0                # relative pressure drop condenser/gas cooler [-]
    dp_evap: float = 0.0                # relative pressure drop evaporator [-]
    allow_transcritical: bool = True
    T0: float = 15.0 + K                # dead-state temperature for exergy [K]
    limits: Limits = field(default_factory=Limits)
    options: dict = field(default_factory=dict)
    n_profile: int = 40                 # discretisation of heat-exchanger profiles
    backend: str | None = None          # CoolProp backend override

    def opt(self, key, default):
        return self.options.get(key, default)


@dataclass
class CycleResult:
    topology: str
    fluid: str
    COP: float
    Q_sink: float
    Q_source: float
    W_el: float
    W_shaft: float
    W_exp: float
    p_lo: float
    p_hi: float
    states: dict
    m_dot: dict
    hx: dict
    compressors: dict
    COP_Lorenz: float
    eta_II: float
    eta_ex: float
    exergy_destruction: dict
    constraints: dict
    transcritical: bool
    extra: dict = field(default_factory=dict)
    solve_time: float = 0.0
    iterations: int = 0

    @property
    def feasible(self) -> bool:
        return all(v >= -1e-6 for v in self.constraints.values())

    @property
    def violated(self) -> list[str]:
        return [k for k, v in self.constraints.items() if v < -1e-6]

    def to_flat(self) -> dict:
        """Flat dict of scalar outputs (used to build surrogate training data)."""
        d = {"COP": self.COP, "Q_sink": self.Q_sink, "Q_source": self.Q_source, "W_el": self.W_el,
             "W_shaft": self.W_shaft, "W_exp": self.W_exp, "p_lo": self.p_lo, "p_hi": self.p_hi,
             "PR_total": self.p_hi / self.p_lo, "COP_Lorenz": self.COP_Lorenz, "eta_II": self.eta_II,
             "eta_ex": self.eta_ex, "transcritical": float(self.transcritical), "feasible": float(self.feasible),
             "solve_time": self.solve_time}
        for k, v in self.m_dot.items():
            d[f"m_{k}"] = v
        for name, hx in self.hx.items():
            d.update(hx.summary())
        T_dis = []
        V_suc = 0.0
        for name, c in self.compressors.items():
            for key in ("PR", "eta_is", "eta_vol", "T_out", "V_suc", "V_swept", "W_shaft", "min_superheat", "m"):
                d[f"{name}_{key}"] = c[key]
            T_dis.append(c["T_out"])
            V_suc += c["V_suc"]
        d["T_dis_max"] = max(T_dis) if T_dis else math.nan
        d["V_suc_total"] = V_suc
        d["VHC"] = self.Q_sink / V_suc if V_suc > 0 else math.nan      # volumetric heating capacity [J/m3]
        for k, v in self.exergy_destruction.items():
            d[f"Exd_{k}"] = v
        for k, v in self.constraints.items():
            d[f"margin_{k}"] = v
        d.update(self.extra)
        return d

    def state_table(self):
        """States as a pandas DataFrame (p in bar, T in C, h/s in kJ)."""
        import pandas as pd
        rows = []
        for name, st in self.states.items():
            rows.append({"state": name, "p_bar": st.p / 1e5, "T_C": st.T - K, "h_kJkg": st.h / 1e3,
                         "s_kJkgK": st.s / 1e3, "x": st.Q if st.Q >= 0 else None})
        return pd.DataFrame(rows).set_index("state")

    def summary(self) -> str:
        lines = [f"{self.topology} / {self.fluid}: COP {self.COP:.3f} (Lorenz {self.COP_Lorenz:.2f}, "
                 f"eta_II {self.eta_II:.3f}), p_lo {self.p_lo / 1e5:.2f} bar, p_hi {self.p_hi / 1e5:.2f} bar"
                 + (" [transcritical]" if self.transcritical else ""),
                 f"Q_sink {self.Q_sink / 1e3:.1f} kW, W_el {self.W_el / 1e3:.1f} kW, Q_source {self.Q_source / 1e3:.1f} kW"]
        for n, c in self.compressors.items():
            lines.append(f"  {n}: PR {c['PR']:.2f}, eta_is {c['eta_is']:.3f}, T_dis {c['T_out'] - K:.1f} C, "
                         f"V_suc {c['V_suc'] * 3600:.0f} m3/h")
        for n, hx in self.hx.items():
            lines.append(f"  {n}: Q {hx.Q / 1e3:.1f} kW, UA {hx.UA / 1e3:.2f} kW/K, dT_min {hx.dT_min:.2f} K")
        if not self.feasible:
            lines.append(f"  VIOLATED: {self.violated}")
        return "\n".join(lines)


# =============================================================================== evaluation record
@dataclass
class Evaluation:
    """Per-kg-of-condenser-flow description of a cycle at fixed (p_lo, p_hi)."""

    p_lo: float
    p_hi: float
    points: dict                          # name -> (p, h)
    cond: tuple                           # refrigerant (p_cold, h_cold, p_hot, h_hot) of heat rejection
    evap: tuple                           # refrigerant (p_cold, h_cold, p_hot, h_hot) of heat absorption
    m_evap: float                         # evaporator mass flow per kg condenser flow
    compressions: dict                    # name -> (CompressionResult, mass fraction)
    w_exp: float = 0.0                    # recovered expander work per kg condenser flow
    internal_hx: dict = field(default_factory=dict)   # name -> (hot(p0,h0,p1,h1), cold(p0,h0,p1,h1), m_hot, m_cold)
    entropy: dict = field(default_factory=dict)       # filled in finalize
    flows: dict = field(default_factory=dict)         # name -> mass fraction for reporting
    extra: dict = field(default_factory=dict)

    @property
    def q_cond(self):
        return self.cond[3] - self.cond[1]

    @property
    def q_evap(self):
        return self.m_evap * (self.evap[3] - self.evap[1])

    @property
    def w_shaft(self):
        return sum(c.w_shaft * m for c, m in self.compressions.values())


# =============================================================================== topology base
_REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def list_topologies() -> list[str]:
    return sorted(_REGISTRY)


def get_topology(name: str) -> type:
    if name not in _REGISTRY:
        raise KeyError(f"unknown topology {name!r}; available: {list_topologies()}")
    return _REGISTRY[name]


class Topology(ABC):
    """Base class of a vapour-compression cycle topology."""

    name = "base"
    #: option name -> (default, description); topology-specific
    OPTIONS: dict = {}
    #: options every topology accepts
    COMMON_OPTIONS: dict = {
        "dT_gc_approach": (None, "transcritical: gas-cooler outlet minus sink inlet temperature [K] "
                                 "(default = dT_pinch_cond)"),
        "p_hi_max_tc": (None, "transcritical: upper bound of the high pressure [Pa] (default 3 p_crit)"),
    }

    def __init__(self, spec: CycleSpec):
        self.spec = spec
        self.fluid: Fluid = get_fluid(spec.fluid, spec.backend)
        allowed = {**self.COMMON_OPTIONS, **self.OPTIONS}
        self.o = {k: spec.options.get(k, v[0]) for k, v in allowed.items()}
        unknown = set(spec.options) - set(allowed) - {"_tag"}
        if unknown:
            raise ValueError(f"{self.name}: unknown options {sorted(unknown)}; valid: {sorted(self.OPTIONS)}")
        self._n_iter = 0

    # ------------------------------------------------------------------ to implement
    @abstractmethod
    def evaluate(self, p_lo: float, p_hi: float, n: int | None = None) -> Evaluation:
        ...

    # ------------------------------------------------------------------ pressure helpers
    def p_cond_out(self, p_hi):
        return p_hi * (1.0 - self.spec.dp_cond)

    def p_evap_in(self, p_lo):
        return p_lo / (1.0 - self.spec.dp_evap)

    def T_gc_out(self) -> float:
        """Gas-cooler outlet temperature for transcritical operation (cold-end approach)."""
        a = self.o.get("dT_gc_approach")
        return self.spec.sink.T_cold_end + (self.spec.dT_pinch_cond if a is None else a)

    def h_heat_rejection_out(self, p_hi: float) -> float:
        """Refrigerant enthalpy leaving the condenser / gas cooler."""
        f = self.fluid
        p = self.p_cond_out(p_hi)
        if p < f.p_crit * 0.999:
            from .components import h_subcooled
            return h_subcooled(f, p, self.spec.dT_subcool)
        return f.h_pT(p, self.T_gc_out())

    # ------------------------------------------------------------------ pinch functions
    def _hx_check(self, side: str, ev: Evaluation, n: int) -> float:
        s = self.spec
        if side == "cond":
            f, T_ref, T_sink, _ = stream_vs_refrigerant(self.fluid, ev.cond, s.sink, n)
            return float(np.min(T_ref - T_sink))
        f, T_ref, T_src, _ = stream_vs_refrigerant(self.fluid, ev.evap, s.source, n)
        return float(np.min(T_src - T_ref))

    def _p_bounds_lo(self):
        s, fl = self.spec, self.fluid
        T_up = s.source.T_hot_end - s.dT_pinch_evap - 1e-3
        T_up = min(T_up, fl.T_crit - 0.5)
        T_low = max(fl.T_triple + 0.5, fl.T_min + 0.5, s.source.T_cold_end - 90.0)
        if T_up <= T_low:
            raise Infeasible("source temperature outside the fluid's saturation range")
        return fl.p_sat(T_low), fl.p_sat(T_up)

    def _p_bounds_hi_sub(self, p_lo):
        s, fl = self.spec, self.fluid
        T_lo_sat = fl.T_sat(p_lo)
        T_low = max(s.sink.T_cold_end, T_lo_sat + 0.5)
        T_up = fl.T_crit - s.limits.dT_crit_margin
        if T_up <= T_low:
            return None
        return fl.p_sat(T_low) / max(1e-6, 1.0 - s.dp_cond) * 1.0001, fl.p_sat(T_up) / max(1e-6, 1.0 - s.dp_cond)

    # ------------------------------------------------------------------ solvers
    def _solve_p_hi(self, p_lo: float, n: int) -> tuple[float, bool]:
        """Return (p_hi, transcritical)."""
        s = self.spec
        def g(p):
            try:
                return self._hx_check("cond", self.evaluate(p_lo, p, n), n) - s.dT_pinch_cond
            except PropertyError:
                return -1.0
        b = self._p_bounds_hi_sub(p_lo)
        if b is not None:
            lo, hi = b
            g_hi = g(hi)
            if g_hi >= 0:
                g_lo = g(lo)
                if g_lo >= 0:
                    return lo, False
                return brentq(g, lo, hi, xtol=1e-3, rtol=1e-9, maxiter=200), False
        if not s.allow_transcritical:
            raise Infeasible(f"sink too hot for subcritical operation with {self.fluid.name} "
                             f"(T_crit {self.fluid.T_crit - K:.1f} C)")
        return self._solve_transcritical(p_lo, n), True

    def _solve_transcritical(self, p_lo: float, n: int) -> float:
        s, fl = self.spec, self.fluid
        # the cold-end approach equals the pinch by construction -> small tolerance
        g = lambda p: self._hx_check("cond", self.evaluate(p_lo, p, n), n) - s.dT_pinch_cond + 1e-4
        lo = fl.p_crit * 1.01
        hi = min(self.o.get("p_hi_max_tc") or 3.0 * fl.p_crit, fl.p_max * 0.95)
        if g(hi) < 0:
            raise Infeasible("gas cooler cannot reach the sink temperature within the pressure range")
        p_min = lo if g(lo) >= 0 else brentq(g, lo, hi, xtol=10.0, maxiter=200)

        def neg_cop(p):
            ev = self.evaluate(p_lo, p, n)
            w = ev.w_shaft - ev.w_exp
            return -ev.q_cond / w if w > 0 else 0.0

        r = minimize_scalar(neg_cop, bounds=(p_min, min(hi, 2.0 * p_min)), method="bounded",
                            options={"xatol": max(1.0, 1e-5 * p_min)})
        p_opt = r.x
        # re-check pinch (optimum must not violate it)
        return p_opt if g(p_opt) >= -1e-6 else p_min

    def _solve_p_lo(self, p_hi: float, n: int) -> float:
        s, fl = self.spec, self.fluid
        lo_abs, hi = self._p_bounds_lo()
        hi = min(hi, p_hi * 0.999)
        g = lambda p: self._hx_check("evap", self.evaluate(p, p_hi, n), n) - s.dT_pinch_evap
        try:
            g_hi = g(hi)
        except PropertyError:
            g_hi = -1.0
        if g_hi >= 0:
            return hi
        # robust lower bracket: step down in saturation temperature until the pinch is met;
        # very low pressures can push the compressor outside the property range, so don't jump there directly
        T_hi = fl.T_sat(hi)
        lo = None
        for dT in (10.0, 25.0, 45.0, 70.0, 100.0):
            T_try = T_hi - dT
            if T_try <= fl.T_triple + 0.5 or T_try <= fl.T_min + 0.5:
                break
            p_try = max(fl.p_sat(T_try), lo_abs)
            try:
                if g(p_try) >= 0:
                    lo = p_try
                    break
            except PropertyError:
                break
            if p_try <= lo_abs:
                break
        if lo is None:
            raise Infeasible("evaporator pinch cannot be met in the admissible pressure range")
        return brentq(g, lo, hi, xtol=1e-3, rtol=1e-9, maxiter=200)

    def initial_p_lo(self) -> float:
        s, fl = self.spec, self.fluid
        T = min(s.source.T_cold_end - s.dT_pinch_evap - 1.0, s.source.T_hot_end - s.dT_pinch_evap - s.dT_superheat - 1.0)
        T = min(T, fl.T_crit - 2.0)
        T = max(T, fl.T_triple + 1.0, fl.T_min + 1.0)
        return fl.p_sat(T)

    def solve_pressures(self, n: int, tol: float = 1e-7, max_iter: int = 50) -> tuple[float, float, bool]:
        p_lo = self.initial_p_lo()
        p_hi, tc = None, False
        for it in range(1, max_iter + 1):
            p_hi_new, tc = self._solve_p_hi(p_lo, n)
            p_lo_new = self._solve_p_lo(p_hi_new, n)
            done = p_hi is not None and abs(p_lo_new - p_lo) / p_lo < tol and abs(p_hi_new - p_hi) / p_hi_new < tol
            p_lo, p_hi = p_lo_new, p_hi_new
            self._n_iter = it
            if done:
                break
        else:
            raise Infeasible("pressure iteration did not converge")
        return p_lo, p_hi, tc

    # ------------------------------------------------------------------ public API
    def solve(self) -> CycleResult:
        t0 = time.perf_counter()
        n = self.spec.n_profile
        p_lo, p_hi, tc = self.solve_pressures(n)
        res = self.finalize(self.evaluate(p_lo, p_hi, n), tc)
        res.solve_time = time.perf_counter() - t0
        res.iterations = self._n_iter
        return res

    # ------------------------------------------------------------------ post-processing
    def finalize(self, ev: Evaluation, transcritical: bool) -> CycleResult:
        s, fl, n = self.spec, self.fluid, self.spec.n_profile
        m = s.Q_sink / ev.q_cond                       # condenser mass flow [kg/s]
        Q_src = m * ev.q_evap
        W_shaft = m * ev.w_shaft
        W_exp = m * ev.w_exp
        eta_el = s.compressor.eta_el
        W_el = W_shaft / eta_el - W_exp * eta_el      # expander drives a generator / shares the shaft
        COP = s.Q_sink / W_el

        # --- heat exchangers on the real duty
        hx = {}
        f, T_ref, T_sink, z = stream_vs_refrigerant(fl, ev.cond, s.sink, n, with_zones=True)
        hx["cond"] = analyse("cond", s.Q_sink, f, T_ref, T_sink, z)
        f, T_ref, T_src, z = stream_vs_refrigerant(fl, ev.evap, s.source, n, with_zones=True)
        hx["evap"] = analyse("evap", Q_src, f, T_src, T_ref, z)
        internal_dT = {}
        for name, (hot, cold, m_hot, m_cold) in ev.internal_hx.items():
            Q = m * m_hot * (hot[3] - hot[1])
            if Q <= 0:
                continue
            fh, Th, Tc = refrigerant_vs_refrigerant(fl, hot, cold, n)
            hx[name] = analyse(name, Q, fh, Th, Tc)
            internal_dT[name] = hx[name].dT_min

        # --- compressors
        comps = {}
        for name, (c, mfrac) in ev.compressions.items():
            mc = m * mfrac
            V_suc = mc / c.rho_in
            comps[name] = {"PR": c.PR, "eta_is": c.eta_is, "eta_vol": c.eta_vol, "T_out": c.T_out, "T_in": c.T_in,
                           "V_suc": V_suc, "V_swept": V_suc / max(c.eta_vol, 1e-6), "W_shaft": mc * c.w_shaft,
                           "min_superheat": c.min_superheat, "m": mc, "p_in": c.p_in, "p_out": c.p_out}

        # --- states
        states = {k: fl.ph(p, h) for k, (p, h) in ev.points.items()}

        # --- second-law metrics
        T_sink_m, T_src_m = s.sink.T_mean, s.source.T_mean
        COP_L = T_sink_m / (T_sink_m - T_src_m) if T_sink_m > T_src_m else math.inf
        T0 = s.T0
        Ex_sink = s.Q_sink * (1.0 - T0 / T_sink_m)
        Ex_src = Q_src * (1.0 - T0 / T_src_m)
        eta_ex = (Ex_sink - Ex_src) / W_el if W_el > 0 else math.nan
        exd = self.exergy_destruction(ev, m, states, Q_src, W_shaft, W_el)

        # --- constraint margins (>= 0 satisfied)
        L = s.limits
        cons = {
            "T_dis": L.T_dis_max - max(c["T_out"] for c in comps.values()),
            "p_max": (L.p_max - max(c["p_out"] for c in comps.values())) / 1e5,
            "p_min": (min(c["p_in"] for c in comps.values()) - L.p_min) / 1e5,
            "PR": L.PR_max - max(c["PR"] for c in comps.values()),
            "wet_compression": min(c["min_superheat"] for c in comps.values()) - L.superheat_comp_min,
        }
        if not transcritical:
            cons["crit_margin"] = (fl.T_crit - fl.T_sat(self.p_cond_out(ev.p_hi))) - L.dT_crit_margin + 1e-9
        for k, v in internal_dT.items():
            cons[f"dT_{k}"] = v - L.dT_internal_min
        cons.update(ev.extra.pop("_constraints", {}))

        m_dot = {"ref_cond": m, "ref_evap": m * ev.m_evap,
                 "sink": s.sink.mass_flow(s.Q_sink), "source": s.source.mass_flow(Q_src)}
        for k, v in ev.flows.items():
            m_dot[f"ref_{k}"] = m * v
        return CycleResult(self.name, fl.name, COP, s.Q_sink, Q_src, W_el, W_shaft, W_exp, ev.p_lo, ev.p_hi,
                           states, m_dot, hx, comps, COP_L, COP / COP_L, eta_ex, exd, cons, transcritical,
                           extra=dict(ev.extra))

    def exergy_destruction(self, ev: Evaluation, m: float, states: dict, Q_src: float, W_shaft: float,
                           W_el: float) -> dict:
        """Lumped exergy destruction [W]: heat transfer (cond/evap), compression+motor, expansion+internal HX.

        Computed from entropy generation of the two external heat exchangers and the
        overall balance, so it is valid for every topology without per-state bookkeeping:
            sum(Exd) = W_el - (Ex_sink - Ex_src).
        """
        s, fl, T0 = self.spec, self.fluid, self.spec.T0
        # condenser: refrigerant entropy change + sink entropy gain
        p0, h0, p1, h1 = ev.cond
        ds_ref_c = fl.s_ph(p0, h0) - fl.s_ph(p1, h1)          # negative (cooling)
        Sgen_c = m * ds_ref_c + s.Q_sink / s.sink.T_mean
        p0, h0, p1, h1 = ev.evap
        ds_ref_e = fl.s_ph(p1, h1) - fl.s_ph(p0, h0)
        Sgen_e = m * ev.m_evap * ds_ref_e - Q_src / s.source.T_mean
        Ex_sink = s.Q_sink * (1.0 - T0 / s.sink.T_mean)
        Ex_src = Q_src * (1.0 - T0 / s.source.T_mean)
        total = W_el - (Ex_sink - Ex_src)
        eta_el = s.compressor.eta_el
        W_exp = m * ev.w_exp
        motor = (W_shaft / eta_el - W_shaft) + (W_exp - W_exp * eta_el)   # motor/drive + generator losses
        d = {"cond": T0 * Sgen_c, "evap": T0 * Sgen_e, "motor": motor}
        d["compression_expansion_other"] = total - sum(d.values())
        d["total"] = total
        return d


def feasibility_score(res: "CycleResult", feasible_first: bool = True) -> float:
    """Score for 1-D design searches inside topologies: COP when all limits hold,
    otherwise minus the summed constraint violation (so feasible designs always win)."""
    if not feasible_first or res.feasible:
        return res.COP
    return -sum(-v for v in res.constraints.values() if v < 0)


# =============================================================================== convenience
def solve_cycle(topology: str, spec: CycleSpec) -> CycleResult:
    return get_topology(topology)(spec).solve()
