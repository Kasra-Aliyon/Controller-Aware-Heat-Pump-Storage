"""Heat-exchanger analysis on a common normalised heat axis.

Both streams are discretised into ``n`` equal-duty segments. For each segment
the log-mean temperature difference gives the local UA contribution, so the
total ``UA = sum(dQ_i / LMTD_i)`` correctly handles phase changes, temperature
glides and pinches inside the exchanger (the usual single-LMTD formula does not).

Refrigerant-side zones (superheated / two-phase / subcooled / supercritical) are
tracked so the costing module can use zone-specific heat-transfer coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..fluids.properties import Fluid
from .streams import N_PROFILE


@dataclass
class HXResult:
    name: str
    Q: float                       # duty [W]
    dT_min: float                  # minimum temperature difference [K]
    f_pinch: float                 # location of the pinch on the normalised heat axis
    UA: float                      # [W/K]
    UA_zones: dict = field(default_factory=dict)   # zone -> UA [W/K]
    Q_zones: dict = field(default_factory=dict)    # zone -> duty [W]
    dT_hot_end: float = math.nan
    dT_cold_end: float = math.nan
    T_hot: np.ndarray | None = None   # profiles (for T-Q plots)
    T_cold: np.ndarray | None = None
    f: np.ndarray | None = None

    @property
    def LMTD_eff(self) -> float:
        """Effective mean temperature difference Q/UA [K]."""
        return self.Q / self.UA if self.UA > 0 else math.nan

    def summary(self) -> dict:
        d = {f"Q_{self.name}": self.Q, f"UA_{self.name}": self.UA, f"dTmin_{self.name}": self.dT_min,
             f"fpinch_{self.name}": self.f_pinch}
        for z, v in self.UA_zones.items():
            d[f"UA_{self.name}_{z}"] = v
        return d


def phase_kinks(fluid: Fluid, p_cold: float, h_cold: float, p_hot: float, h_hot: float) -> list[float]:
    """Heat fractions of the bubble and dew points on a refrigerant path (constant pressure only)."""
    if abs(p_hot - p_cold) > 1e-6 * max(p_hot, 1.0) or p_cold >= fluid.p_crit or h_hot <= h_cold:
        return []
    out = []
    for q in (0.0, 1.0):
        fr = (fluid.h_pQ(p_cold, q) - h_cold) / (h_hot - h_cold)
        if 1e-9 < fr < 1.0 - 1e-9:
            out.append(fr)
    return out


def make_grid(n: int, *kinks) -> np.ndarray:
    """Uniform grid on [0, 1] with the given kink locations inserted (exact pinch at phase boundaries)."""
    parts = [np.linspace(0.0, 1.0, n + 1)] + [np.asarray(k, float) for k in kinks if len(k)]
    return np.unique(np.concatenate(parts))


def refrigerant_profile(fluid: Fluid, p_cold: float, h_cold: float, p_hot: float, h_hot: float,
                        n: int = N_PROFILE, with_zones: bool = False, f: np.ndarray | None = None
                        ) -> tuple[np.ndarray, np.ndarray, list[str] | None]:
    """T(f) (and optionally zone labels) of the refrigerant between its cold-end and hot-end states.

    Pressure varies linearly between the ends (allows heat-exchanger pressure drops).
    Zone labels are per segment: "vapour", "twophase", "liquid" or "supercritical".
    If ``f`` is not given, a uniform grid with the refrigerant's phase boundaries inserted is used.
    """
    if f is None:
        f = make_grid(n, phase_kinks(fluid, p_cold, h_cold, p_hot, h_hot))
    p = p_cold + f * (p_hot - p_cold)
    h = h_cold + f * (h_hot - h_cold)
    T = np.array([fluid.T_ph(pi, hi) for pi, hi in zip(p, h)])
    zones = None
    if with_zones:
        zones = []
        pm = 0.5 * (p[1:] + p[:-1])
        hm = 0.5 * (h[1:] + h[:-1])
        const_p = abs(p_hot - p_cold) < 1e-6 * max(p_hot, 1.0)
        sat = _sat_bounds(fluid, pm[0]) if const_p else None
        for pi, hi in zip(pm, hm):
            zones.append(_zone(hi, sat if const_p else _sat_bounds(fluid, pi)))
    return f, T, zones


def _sat_bounds(fluid: Fluid, p: float):
    if p >= fluid.p_crit:
        return None
    return fluid.h_pQ(p, 0.0), fluid.h_pQ(p, 1.0)


def _zone(h: float, sat) -> str:
    if sat is None:
        return "supercritical"
    hl, hv = sat
    if h < hl:
        return "liquid"
    if h > hv:
        return "vapour"
    return "twophase"


def stream_vs_refrigerant(fluid: Fluid, ref: tuple, stream, n: int, with_zones: bool = False):
    """Common grid (uniform + both sides' kinks) and both temperature profiles.

    ``ref`` = (p_cold, h_cold, p_hot, h_hot) of the refrigerant; returns (f, T_ref, T_stream, zones).
    """
    p0, h0, p1, h1 = ref
    f = make_grid(n, phase_kinks(fluid, p0, h0, p1, h1), stream.kinks())
    f, T_ref, zones = refrigerant_profile(fluid, p0, h0, p1, h1, n, with_zones, f=f)
    return f, T_ref, stream.T_at(f), zones


def refrigerant_vs_refrigerant(fluid: Fluid, hot: tuple, cold: tuple, n: int):
    """Common grid for an internal heat exchanger (IHX, economiser, recuperator)."""
    f = make_grid(n, phase_kinks(fluid, *hot), phase_kinks(fluid, *cold))
    _, Th, _ = refrigerant_profile(fluid, *hot, n=n, f=f)
    _, Tc, _ = refrigerant_profile(fluid, *cold, n=n, f=f)
    return f, Th, Tc


def analyse(name: str, Q: float, f: np.ndarray, T_hot: np.ndarray, T_cold: np.ndarray,
            zones: list[str] | None = None, keep_profiles: bool = False) -> HXResult:
    """Pinch and UA of a counter-flow exchanger given both T(f) profiles (same f grid)."""
    dT = T_hot - T_cold
    i = int(np.argmin(dT))
    dT_min = float(dT[i])
    UA = math.inf
    UA_z: dict[str, float] = {}
    Q_z: dict[str, float] = {}
    if dT_min > 0:
        a, b = dT[:-1], dT[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            lmtd = np.where(np.abs(a - b) > 1e-9, (a - b) / np.log(a / b), 0.5 * (a + b))
        dQ = Q * np.diff(f)
        ua_seg = dQ / lmtd
        UA = float(ua_seg.sum())
        if zones is not None:
            for z, u, q in zip(zones, ua_seg, dQ):
                UA_z[z] = UA_z.get(z, 0.0) + float(u)
                Q_z[z] = Q_z.get(z, 0.0) + float(q)
    res = HXResult(name, Q, dT_min, float(f[i]), UA, UA_z, Q_z, float(dT[-1]), float(dT[0]))
    if keep_profiles:
        res.T_hot, res.T_cold, res.f = T_hot, T_cold, f
    return res


def ua_from_effectiveness(eps: float, C_min: float, C_max: float) -> float:
    """Counter-flow UA from effectiveness (single-phase, for the IHX)."""
    if C_min <= 0:
        return 0.0
    Cr = C_min / C_max if C_max > 0 else 0.0
    eps = min(max(eps, 1e-9), 0.999999)
    if abs(1 - Cr) < 1e-6:
        ntu = eps / (1 - eps)
    else:
        ntu = math.log((1 - eps * Cr) / (1 - eps)) / (1 - Cr)
    return ntu * C_min
