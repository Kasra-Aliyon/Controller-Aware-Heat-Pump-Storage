"""Steady-state component models used by all cycle topologies (per unit mass flow)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..fluids.properties import Fluid, PropertyError
from .compressor import CompressorModel


@dataclass
class CompressionResult:
    h_in: float
    p_in: float
    p_out: float
    h_out: float
    h_out_is: float
    w_shaft: float          # specific shaft work [J/kg]
    eta_is: float
    eta_vol: float
    PR: float
    T_out: float
    rho_in: float
    T_in: float
    min_superheat: float    # [K] min superheat along the isentropic path (< 0: wet compression)


def compress(fluid: Fluid, p_in: float, h_in: float, p_out: float, model: CompressorModel,
             speed: float = 1.0, n_check: int = 5) -> CompressionResult:
    """Adiabatic compression with isentropic efficiency (+ optional heat loss fraction).

    ``min_superheat`` is checked on ``n_check`` pressures along the isentrope from
    the suction state. HTHP fluids with an overhanging saturated-vapour line
    (R1233zd(E), R1336mzz(Z), pentanes, ...) enter the two-phase region during
    compression unless the suction gas is superheated; this margin captures that.
    """
    if p_out <= p_in:
        raise PropertyError("compressor outlet pressure must exceed inlet pressure")
    st_in = fluid.ph(p_in, h_in)
    PR = p_out / p_in
    eta = model.eta_is(PR, speed)
    h_is = fluid.h_ps(p_out, st_in.s)
    w = (h_is - h_in) / eta
    h_out = h_in + w * (1.0 - model.heat_loss)
    T_out = fluid.T_ph(p_out, h_out)
    min_sh = _min_superheat_along(fluid, st_in.s, p_in, p_out, n_check, h_in)
    return CompressionResult(h_in, p_in, p_out, h_out, h_is, w, eta, model.eta_vol(PR, speed), PR, T_out,
                             st_in.rho, st_in.T, min_sh)


def _min_superheat_along(fluid: Fluid, s: float, p_in: float, p_out: float, n: int, h_in: float) -> float:
    """Minimum (T - T_sat) along the isentrope; inside the dome a negative pseudo-superheat
    proportional to the liquid fraction is returned so the margin stays continuous."""
    ps = np.geomspace(p_in, p_out, n + 1)
    worst = math.inf
    for i, p in enumerate(ps):
        if p >= fluid.p_crit:
            continue
        hv = fluid.h_pQ(p, 1.0)
        h = h_in if i == 0 else fluid.h_ps(p, s)
        if h >= hv:
            margin = fluid.T_ph(p, h) - fluid.T_sat(p)
        else:
            hl = fluid.h_pQ(p, 0.0)
            margin = -50.0 * (hv - h) / max(hv - hl, 1.0)     # -50 K at saturated liquid
        worst = min(worst, margin)
    return worst if math.isfinite(worst) else 100.0


def throttle(fluid: Fluid, h_in: float, p_out: float) -> float:
    """Isenthalpic expansion valve: returns outlet enthalpy (= inlet)."""
    return h_in


@dataclass
class ExpansionResult:
    h_out: float
    w_out: float            # specific work recovered [J/kg] (shaft)


def expand(fluid: Fluid, p_in: float, h_in: float, p_out: float, eta_is: float) -> ExpansionResult:
    """Two-phase / liquid expander (work recovery instead of a throttle)."""
    s_in = fluid.s_ph(p_in, h_in)
    h_is = fluid.h_ps(p_out, s_in)
    h_out = h_in - eta_is * (h_in - h_is)
    return ExpansionResult(h_out, h_in - h_out)


def mix(m1: float, h1: float, m2: float, h2: float) -> float:
    """Adiabatic mixing enthalpy."""
    return (m1 * h1 + m2 * h2) / (m1 + m2)


def h_subcooled(fluid: Fluid, p: float, dT_sc: float) -> float:
    """Condenser outlet enthalpy with ``dT_sc`` K subcooling (saturated liquid if 0)."""
    if dT_sc <= 1e-9:
        return fluid.h_pQ(p, 0.0)
    return fluid.h_pT(p, fluid.T_sat(p) - dT_sc)


def h_superheated(fluid: Fluid, p: float, dT_sh: float) -> float:
    """Evaporator outlet enthalpy with ``dT_sh`` K superheat (saturated vapour if 0)."""
    if dT_sh <= 1e-9:
        return fluid.h_pQ(p, 1.0)
    return fluid.h_pT(p, fluid.T_sat(p) + dT_sh)
