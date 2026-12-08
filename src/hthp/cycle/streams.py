"""External heat sinks and heat sources.

Each stream exposes its temperature profile T(f) over the *normalised heat
fraction* f in [0, 1], measured from the stream's cold end to its hot end:

* a sink (cold stream) is heated from its inlet (f = 0) to its outlet (f = 1);
* a source (hot stream) is cooled from its inlet (f = 1) to its outlet (f = 0).

Because both sides of a heat exchanger are expressed on the same f-axis, the
pinch check and the UA integration in :mod:`hthp.cycle.hx` do not need mass
flows. Mass flows follow afterwards from the duty: ``m = Q / dh``.

Supported stream types cover the industrial cases in the literature base:
pressurised hot water / thermal oil (sensible), steam generation from feed
water (``SteamGeneration`` – the steam-generating heat pump case, L0027),
condensing waste vapour (``CondensingStream``) and an idealised constant
temperature reservoir.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import math

import numpy as np

from ..fluids.properties import get_fluid

N_PROFILE = 60


def _liquid_pressure(fluid_name: str, T_max: float, margin: float = 1.0e5) -> float:
    """Pressure that keeps a liquid stream subcooled up to T_max (+1 bar margin, >= 1 atm)."""
    f = get_fluid(fluid_name)
    if T_max >= f.T_crit:
        return max(1.5 * f.p_crit, 101325.0)
    try:
        return max(f.p_sat(T_max) + margin, 101325.0)
    except Exception:
        return 101325.0


class HeatStream:
    """Base class. Sub-classes define ``h_cold``, ``h_hot`` and ``_T_of_h``."""

    fluid: str = "Water"
    role: str = "sink"          # "sink" (cold stream) or "source" (hot stream)

    # -- interface -----------------------------------------------------------
    @property
    def T_cold_end(self) -> float:
        raise NotImplementedError

    @property
    def T_hot_end(self) -> float:
        raise NotImplementedError

    @property
    def dh(self) -> float:
        """Specific enthalpy change between the two ends [J/kg] (inf for constant-T reservoirs)."""
        return self.h_hot - self.h_cold

    @property
    def ds(self) -> float:
        return self.s_hot - self.s_cold

    @property
    def T_mean(self) -> float:
        """Entropic (thermodynamic) mean temperature dh/ds [K] – used for the Lorenz COP."""
        return self.dh / self.ds

    @property
    def T_in(self) -> float:
        return self.T_cold_end if self.role == "sink" else self.T_hot_end

    @property
    def T_out(self) -> float:
        return self.T_hot_end if self.role == "sink" else self.T_cold_end

    def profile(self, n: int = N_PROFILE) -> tuple[np.ndarray, np.ndarray]:
        """(f, T) arrays with f from cold end (0) to hot end (1)."""
        return self._profile_cached(n)

    def kinks(self) -> list[float]:
        """Heat fractions where the profile has a slope discontinuity (phase boundaries)."""
        return []

    def T_at(self, f: np.ndarray) -> np.ndarray:
        """Temperatures at arbitrary heat fractions.

        Streams queried repeatedly (design solves) build a fine cached grid (with kinks) and
        interpolate; the first two queries are evaluated exactly, which is cheaper for
        short-lived streams (off-design iterations create a new source stream each time).
        """
        fine = self.__dict__.get("_fine")
        if fine is None:
            nq = self.__dict__.get("_nq", 0) + 1
            self.__dict__["_nq"] = nq
            if nq <= 2:
                f = np.asarray(f, float)
                h = self.h_cold + f * (self.h_hot - self.h_cold)
                return np.array([self._T_of_h(hi) for hi in h])
            fg = np.unique(np.concatenate([np.linspace(0.0, 1.0, 241), np.asarray(self.kinks(), float)]))
            h = self.h_cold + fg * (self.h_hot - self.h_cold)
            fine = (fg, np.array([self._T_of_h(hi) for hi in h]))
            self.__dict__["_fine"] = fine
        return np.interp(f, fine[0], fine[1])

    def mass_flow(self, Q: float) -> float:
        return Q / self.dh if math.isfinite(self.dh) else math.inf

    def entropy_rate(self, Q: float) -> float:
        """Entropy flow change of the stream for duty Q [W/K] (positive number)."""
        return Q / self.T_mean

    # -- helpers ----------------------------------------------------------------
    def _profile_cached(self, n):
        cache = self.__dict__.setdefault("_profiles", {})
        if n not in cache:
            f = np.linspace(0.0, 1.0, n + 1)
            h = self.h_cold + f * (self.h_hot - self.h_cold)
            T = np.array([self._T_of_h(hi) for hi in h])
            cache[n] = (f, T)
        return cache[n]

    def describe(self) -> str:
        return f"{type(self).__name__}({self.T_in - 273.15:.1f} C -> {self.T_out - 273.15:.1f} C, {self.fluid})"


@dataclass
class SensibleStream(HeatStream):
    """Single-phase stream (pressurised water, thermal oil, air, process liquid).

    Temperatures in K. ``role`` is "sink" (heated) or "source" (cooled).
    ``fluid`` may be any CoolProp fluid incl. incompressibles, e.g. ``"INCOMP::T66"``.
    """

    T_in_: float = 353.15
    T_out_: float = 393.15
    fluid: str = "Water"
    role: str = "sink"
    p: float | None = None

    def __post_init__(self):
        if self.role == "sink" and not self.T_out_ > self.T_in_:
            raise ValueError("sink outlet must be hotter than inlet")
        if self.role == "source" and not self.T_out_ < self.T_in_:
            raise ValueError("source outlet must be colder than inlet")
        if self.p is None:
            if self.fluid.upper().startswith("INCOMP::"):
                self.p = 5e5
            elif self.fluid in ("Air", "Nitrogen"):
                self.p = 101325.0
            else:
                self.p = _liquid_pressure(self.fluid, max(self.T_in_, self.T_out_))
        self._f = get_fluid(self.fluid)

    @property
    def T_cold_end(self):
        return min(self.T_in_, self.T_out_)

    @property
    def T_hot_end(self):
        return max(self.T_in_, self.T_out_)

    @cached_property
    def h_cold(self):
        return self._f.h_pT(self.p, self.T_cold_end)

    @cached_property
    def h_hot(self):
        return self._f.h_pT(self.p, self.T_hot_end)

    @cached_property
    def s_cold(self):
        return self._f.s_pT(self.p, self.T_cold_end)

    @cached_property
    def s_hot(self):
        return self._f.s_pT(self.p, self.T_hot_end)

    def _T_of_h(self, h):
        return self._f.T_ph(self.p, h)


def sink(T_in: float, T_out: float, fluid: str = "Water", p: float | None = None) -> SensibleStream:
    """Sensible heat sink, temperatures in K."""
    return SensibleStream(T_in, T_out, fluid, "sink", p)


def source(T_in: float, T_out: float, fluid: str = "Water", p: float | None = None) -> SensibleStream:
    """Sensible heat source, temperatures in K."""
    return SensibleStream(T_in, T_out, fluid, "source", p)


@dataclass
class SteamGeneration(HeatStream):
    """Sink that turns feed water at ``T_feed`` into (superheated) steam at ``T_sat``.

    Give either ``T_sat`` [K] or ``p_steam`` [Pa]. ``superheat`` in K above saturation.
    The profile has a sensible preheating part, an isothermal evaporation part and an
    optional superheating part – so the pinch usually sits at the bubble point.
    """

    T_sat: float | None = None
    T_feed: float = 353.15
    superheat: float = 0.0
    p_steam: float | None = None
    fluid: str = "Water"
    role: str = "sink"

    def __post_init__(self):
        self._f = get_fluid(self.fluid)
        if self.p_steam is None:
            if self.T_sat is None:
                raise ValueError("give T_sat or p_steam")
            self.p_steam = self._f.p_sat(self.T_sat)
        else:
            self.T_sat = self._f.T_sat(self.p_steam)
        if self.T_feed >= self.T_sat:
            raise ValueError("feed water must be below saturation temperature")

    @property
    def p(self):
        return self.p_steam

    @property
    def T_cold_end(self):
        return self.T_feed

    @property
    def T_hot_end(self):
        return self.T_sat + self.superheat

    @cached_property
    def h_cold(self):
        return self._f.h_pT(self.p_steam, self.T_feed)

    @cached_property
    def h_hot(self):
        if self.superheat > 0:
            return self._f.h_pT(self.p_steam, self.T_sat + self.superheat)
        return self._f.h_pQ(self.p_steam, 1.0)

    @cached_property
    def s_cold(self):
        return self._f.s_pT(self.p_steam, self.T_feed)

    @cached_property
    def s_hot(self):
        return self._f.s_ph(self.p_steam, self.h_hot)

    def _T_of_h(self, h):
        return self._f.T_ph(self.p_steam, h)

    def kinks(self):
        hl, hv = self._f.h_pQ(self.p_steam, 0.0), self._f.h_pQ(self.p_steam, 1.0)
        return [k for k in ((hl - self.h_cold) / self.dh, (hv - self.h_cold) / self.dh) if 0.0 < k < 1.0]

    @property
    def latent_fraction(self) -> float:
        """Share of the duty that is evaporation (rest is preheating/superheating)."""
        return self._f.latent_heat(self.p_steam) / self.dh

    def describe(self) -> str:
        return (f"SteamGeneration(feed {self.T_feed - 273.15:.1f} C -> steam {self.T_sat - 273.15:.1f} C "
                f"/ {self.p_steam / 1e5:.2f} bar, SH {self.superheat:.1f} K)")


@dataclass
class CondensingStream(HeatStream):
    """Hot source of condensing vapour (e.g. waste steam / exhaust vapour).

    Enters at ``T_sat + superheat_in`` (saturated vapour if 0) and leaves as liquid
    ``subcool`` K below saturation.
    """

    T_sat: float = 373.15
    subcool: float = 0.0
    superheat_in: float = 0.0
    fluid: str = "Water"
    role: str = "source"

    def __post_init__(self):
        self._f = get_fluid(self.fluid)
        self.p = self._f.p_sat(self.T_sat)

    @property
    def T_cold_end(self):
        return self.T_sat - self.subcool

    @property
    def T_hot_end(self):
        return self.T_sat + self.superheat_in

    @cached_property
    def h_cold(self):
        if self.subcool > 0:
            return self._f.h_pT(self.p, self.T_sat - self.subcool)
        return self._f.h_pQ(self.p, 0.0)

    @cached_property
    def h_hot(self):
        if self.superheat_in > 0:
            return self._f.h_pT(self.p, self.T_sat + self.superheat_in)
        return self._f.h_pQ(self.p, 1.0)

    @cached_property
    def s_cold(self):
        return self._f.s_ph(self.p, self.h_cold)

    @cached_property
    def s_hot(self):
        return self._f.s_ph(self.p, self.h_hot)

    def _T_of_h(self, h):
        return self._f.T_ph(self.p, h)

    def kinks(self):
        hl, hv = self._f.h_pQ(self.p, 0.0), self._f.h_pQ(self.p, 1.0)
        return [k for k in ((hl - self.h_cold) / self.dh, (hv - self.h_cold) / self.dh) if 0.0 < k < 1.0]


@dataclass
class ConstantTemperature(HeatStream):
    """Idealised reservoir at constant temperature (infinite heat capacity)."""

    T: float = 333.15
    role: str = "source"
    fluid: str = "ideal"

    @property
    def T_cold_end(self):
        return self.T

    @property
    def T_hot_end(self):
        return self.T

    @property
    def dh(self):
        return math.inf

    @property
    def T_mean(self):
        return self.T

    def profile(self, n: int = N_PROFILE):
        f = np.linspace(0.0, 1.0, n + 1)
        return f, np.full_like(f, self.T)

    def T_at(self, f):
        return np.full(np.shape(f), self.T, dtype=float)

    def mass_flow(self, Q):
        return math.inf


# ---------------------------------------------------------------------------- factory
def make_stream(spec: dict, role: str) -> HeatStream:
    """Build a stream from a flat dict (temperatures in deg C, pressures in bar).

    Examples::

        {"type": "sensible", "T_in": 90, "T_out": 150, "fluid": "Water"}
        {"type": "steam", "T_sat": 150, "T_feed": 100, "superheat": 0}
        {"type": "steam", "p_steam": 4.0, "T_feed": 90}
        {"type": "condensing", "T_sat": 100, "subcool": 5}
        {"type": "constant", "T": 60}
    """
    t = spec.get("type", "sensible")
    K = 273.15
    if t == "sensible":
        return SensibleStream(spec["T_in"] + K, spec["T_out"] + K, spec.get("fluid", "Water"), role,
                              spec.get("p", None) and spec["p"] * 1e5)
    if t == "steam":
        return SteamGeneration(T_sat=None if "p_steam" in spec else spec["T_sat"] + K,
                               T_feed=spec.get("T_feed", 90.0) + K, superheat=spec.get("superheat", 0.0),
                               p_steam=spec["p_steam"] * 1e5 if "p_steam" in spec else None,
                               fluid=spec.get("fluid", "Water"), role=role)
    if t == "condensing":
        return CondensingStream(spec["T_sat"] + K, spec.get("subcool", 0.0), spec.get("superheat_in", 0.0),
                                spec.get("fluid", "Water"), role)
    if t == "constant":
        return ConstantTemperature(spec["T"] + K, role)
    raise ValueError(f"unknown stream type {t!r}")


@dataclass
class FluidPathStream(HeatStream):
    """A refrigerant path at constant pressure between two enthalpies.

    Used internally for the cascade heat exchanger, where the "sink" of the
    low-temperature cycle is the evaporating refrigerant of the high-temperature cycle.
    """

    fluid: str = "R1233zd(E)"
    p: float = 1e5
    h_cold: float = 0.0
    h_hot: float = 0.0
    role: str = "sink"
    backend: str | None = None

    def __post_init__(self):
        self._f = get_fluid(self.fluid, self.backend)

    @property
    def T_cold_end(self):
        return self._f.T_ph(self.p, self.h_cold)

    @property
    def T_hot_end(self):
        return self._f.T_ph(self.p, self.h_hot)

    @property
    def s_cold(self):
        return self._f.s_ph(self.p, self.h_cold)

    @property
    def s_hot(self):
        return self._f.s_ph(self.p, self.h_hot)

    def _T_of_h(self, h):
        return self._f.T_ph(self.p, h)

    def kinks(self):
        if self.p >= self._f.p_crit:
            return []
        hl, hv = self._f.h_pQ(self.p, 0.0), self._f.h_pQ(self.p, 1.0)
        d = self.h_hot - self.h_cold
        return [k for k in ((hl - self.h_cold) / d, (hv - self.h_cold) / d) if 0.0 < k < 1.0]
