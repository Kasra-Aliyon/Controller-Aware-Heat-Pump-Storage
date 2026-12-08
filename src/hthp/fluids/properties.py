"""Thin, fast wrapper around CoolProp's low-level ``AbstractState`` interface.

Why a wrapper:
* ``AbstractState.update`` is 5-20x faster than ``PropsSI`` because it skips string parsing.
* One place to switch backends: ``"HEOS"`` (reference equations of state, default and
  recommended), ``"REFPROP"`` (if a licensed REFPROP is installed; needed for mixtures) or the
  tabulated ``"BICUBIC&HEOS"`` / ``"TTSE&HEOS"``. In tests the tabulated backend was only ~1.5x
  faster for these cycles and shifted COP by several percent near saturation – verify before use.
* Consistent SI units everywhere: Pa, K, J/kg, J/(kg K), kg/m3.

Every function returns plain floats so the cycle code stays readable.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import CoolProp.CoolProp as CP

from .database import resolve_name

# CoolProp input-pair constants (cached as module attributes for speed)
_PH = CP.HmassP_INPUTS
_PT = CP.PT_INPUTS
_PS = CP.PSmass_INPUTS
_PQ = CP.PQ_INPUTS
_QT = CP.QT_INPUTS

DEFAULT_BACKEND = "HEOS"


class PropertyError(RuntimeError):
    """Raised when CoolProp cannot evaluate a state (outside validity range, flash failure)."""


@dataclass(frozen=True)
class State:
    """A full thermodynamic state of a pure fluid."""

    fluid: str
    p: float          # Pa
    T: float          # K
    h: float          # J/kg
    s: float          # J/(kg K)
    rho: float        # kg/m3
    Q: float          # vapour quality; -1 if single phase (CoolProp convention)

    @property
    def T_C(self) -> float:
        return self.T - 273.15

    @property
    def p_bar(self) -> float:
        return self.p / 1e5

    @property
    def two_phase(self) -> bool:
        return 0.0 <= self.Q <= 1.0

    def as_dict(self, prefix: str = "") -> dict:
        return {f"{prefix}p": self.p, f"{prefix}T": self.T, f"{prefix}h": self.h,
                f"{prefix}s": self.s, f"{prefix}rho": self.rho, f"{prefix}Q": self.Q}


class Fluid:
    """Property evaluator for one pure fluid (or a REFPROP mixture string).

    Create through :func:`get_fluid` so instances are cached per process.
    """

    def __init__(self, name: str, backend: str = DEFAULT_BACKEND):
        self.name = resolve_name(name)
        self.backend = backend
        try:
            self._as = CP.AbstractState(backend, self.name)
        except Exception as exc:  # pragma: no cover - depends on CoolProp install
            raise PropertyError(f"cannot create CoolProp state for {self.name!r} ({backend}): {exc}") from exc
        a = self._as
        self.T_crit = a.T_critical()
        self.p_crit = a.p_critical()
        self.M = a.molar_mass()
        try:
            self.T_min = a.Tmin()
            self.T_max = a.Tmax()
            self.p_max = a.pmax()
        except Exception:  # incompressibles may not expose all limits
            self.T_min, self.T_max, self.p_max = 200.0, 800.0, 1e8
        try:
            self.p_triple = a.trivial_keyed_output(CP.iP_triple)
            self.T_triple = a.trivial_keyed_output(CP.iT_triple)
        except Exception:
            self.p_triple, self.T_triple = 1.0, self.T_min

    # ------------------------------------------------------------------ low level
    def _update(self, pair, a, b):
        try:
            self._as.update(pair, a, b)
        except Exception as exc:
            raise PropertyError(f"{self.name}: CoolProp update failed ({a:.6g}, {b:.6g}): {exc}") from exc
        return self._as

    def _state(self) -> State:
        a = self._as
        q = a.Q()
        if not (0.0 <= q <= 1.0) or math.isnan(q):
            q = -1.0
        return State(self.name, a.p(), a.T(), a.hmass(), a.smass(), a.rhomass(), q)

    # ------------------------------------------------------------------ full states
    def ph(self, p: float, h: float) -> State:
        self._update(_PH, h, p)
        return self._state()

    def pT(self, p: float, T: float) -> State:
        self._update(_PT, p, T)
        return self._state()

    def ps(self, p: float, s: float) -> State:
        self._update(_PS, p, s)
        return self._state()

    def pQ(self, p: float, Q: float) -> State:
        self._update(_PQ, p, Q)
        return self._state()

    def TQ(self, T: float, Q: float) -> State:
        self._update(_QT, Q, T)
        return self._state()

    # ------------------------------------------------------------------ scalar shortcuts
    def T_ph(self, p: float, h: float) -> float:
        return self._update(_PH, h, p).T()

    def s_ph(self, p: float, h: float) -> float:
        return self._update(_PH, h, p).smass()

    def rho_ph(self, p: float, h: float) -> float:
        return self._update(_PH, h, p).rhomass()

    def h_pT(self, p: float, T: float) -> float:
        return self._update(_PT, p, T).hmass()

    def s_pT(self, p: float, T: float) -> float:
        return self._update(_PT, p, T).smass()

    def h_ps(self, p: float, s: float) -> float:
        return self._update(_PS, p, s).hmass()

    def h_pQ(self, p: float, Q: float) -> float:
        return self._update(_PQ, p, Q).hmass()

    def T_sat(self, p: float) -> float:
        """Saturation (bubble) temperature at pressure p."""
        return self._update(_PQ, p, 0.0).T()

    def p_sat(self, T: float) -> float:
        """Saturation pressure at temperature T (T must be below T_crit)."""
        return self._update(_QT, 0.0, T).p()

    def cp_ph(self, p: float, h: float) -> float:
        return self._update(_PH, h, p).cpmass()

    def latent_heat(self, p: float) -> float:
        return self.h_pQ(p, 1.0) - self.h_pQ(p, 0.0)

    # ------------------------------------------------------------------ helpers
    def is_subcritical(self, p: float) -> bool:
        return p < self.p_crit

    def saturated_vapour_slope(self, T: float) -> float:
        """ds/dT along the saturated-vapour line [J/(kg K^2)].

        > 0  -> "dry" fluid (isentropic compression from saturated vapour ends superheated);
        < 0  -> "wet" fluid (needs suction superheat to avoid liquid during compression).
        Note: for heat pumps the relevant check is the compression path, which
        :func:`hthp.cycle.components.compress` checks explicitly.
        """
        dT = 0.5
        s1 = self._update(_QT, 1.0, T - dT).smass()
        s2 = self._update(_QT, 1.0, T + dT).smass()
        return (s2 - s1) / (2 * dT)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Fluid({self.name!r}, backend={self.backend!r})"


@lru_cache(maxsize=256)
def _cached_fluid(name: str, backend: str) -> Fluid:
    return Fluid(name, backend)


def get_fluid(name: str, backend: str | None = None) -> Fluid:
    """Cached factory: one ``Fluid`` per (name, backend) per process."""
    return _cached_fluid(resolve_name(name), backend or DEFAULT_BACKEND)


def set_default_backend(backend: str) -> None:
    """Switch the process-wide default backend, e.g. ``"BICUBIC&HEOS"`` for fast sampling."""
    global DEFAULT_BACKEND
    DEFAULT_BACKEND = backend
