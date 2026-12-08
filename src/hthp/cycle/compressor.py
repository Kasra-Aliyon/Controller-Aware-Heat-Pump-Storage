"""Compressor efficiency models.

All models expose ``eta_is(PR, speed)`` (isentropic efficiency) and
``eta_vol(PR, speed)`` (volumetric efficiency) with ``speed`` the rotational
speed relative to design (1.0 = design). They are deliberately simple, smooth
and differentiable so they can be used both in the simulator and, later, inside
surrogate training data with a part-load dimension.

Default coefficients are *generic shapes* reflecting the qualitative behaviour
reported for HTHP compressors (efficiency peaking near the built-in pressure
ratio for screw machines, clearance-driven volumetric losses for piston
machines). Calibrate them to manufacturer data or test-rig results before
quantitative use; the efficiency correlations used in specific HTHP studies
(see theme T01/T04 papers in the literature base) can be entered via
:class:`PolynomialEfficiency`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import math


@dataclass
class CompressorModel:
    kind: str = "base"
    eta_el: float = 0.95        # motor x drive (VSD) x mechanical efficiency
    heat_loss: float = 0.0      # fraction of shaft work lost as heat to ambient
    speed_min: float = 0.3      # admissible relative speed range (part-load)
    speed_max: float = 1.2

    def eta_is(self, PR: float, speed: float = 1.0) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def eta_vol(self, PR: float, speed: float = 1.0) -> float:
        return 0.92

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def _speed_factor(speed: float, a: float) -> float:
        """Generic efficiency penalty away from design speed: 1 - a (n - 1)^2."""
        return max(0.2, 1.0 - a * (speed - 1.0) ** 2)


@dataclass
class ConstantEfficiency(CompressorModel):
    """Fixed isentropic and volumetric efficiency (typical in design studies)."""

    kind: str = "constant"
    eta_is_design: float = 0.70
    eta_vol_design: float = 0.92
    speed_penalty: float = 0.0

    def eta_is(self, PR, speed=1.0):
        return self.eta_is_design * self._speed_factor(speed, self.speed_penalty)

    def eta_vol(self, PR, speed=1.0):
        return self.eta_vol_design


@dataclass
class ScrewCompressor(CompressorModel):
    """Twin-screw style: efficiency peaks at the built-in pressure ratio.

    eta_is = eta_max - k_PR * ln(PR / PR_opt)^2, times a speed penalty.
    eta_vol = eta_vol_0 - c_leak * (PR - 1) / speed   (internal leakage grows at low speed).
    """

    kind: str = "screw"
    eta_max: float = 0.75
    PR_opt: float = 3.5
    k_PR: float = 0.08
    speed_penalty: float = 0.25
    eta_vol_0: float = 0.95
    c_leak: float = 0.01
    eta_min: float = 0.30

    def eta_is(self, PR, speed=1.0):
        e = self.eta_max - self.k_PR * math.log(max(PR, 1.0001) / self.PR_opt) ** 2
        return max(self.eta_min, e * self._speed_factor(speed, self.speed_penalty))

    def eta_vol(self, PR, speed=1.0):
        return max(0.3, self.eta_vol_0 - self.c_leak * (PR - 1.0) / max(speed, 0.1))


@dataclass
class PistonCompressor(CompressorModel):
    """Reciprocating compressor: clearance-volume volumetric efficiency.

    eta_vol = 1 - C (PR^(1/n_poly) - 1) - leak;  eta_is = eta_0 - k (PR - PR_opt)^2.
    """

    kind: str = "piston"
    eta_0: float = 0.72
    PR_opt: float = 4.0
    k_PR: float = 0.004
    clearance: float = 0.04
    n_poly: float = 1.1
    leak: float = 0.03
    speed_penalty: float = 0.2
    eta_min: float = 0.3

    def eta_is(self, PR, speed=1.0):
        e = self.eta_0 - self.k_PR * (PR - self.PR_opt) ** 2
        return max(self.eta_min, e * self._speed_factor(speed, self.speed_penalty))

    def eta_vol(self, PR, speed=1.0):
        return max(0.2, 1.0 - self.clearance * (PR ** (1.0 / self.n_poly) - 1.0) - self.leak)


@dataclass
class TurboCompressor(CompressorModel):
    """Centrifugal (turbo) compressor stage: high efficiency in a narrow speed/PR window.

    Pressure ratio per stage is limited (``PR_stage_max``); use multi-stage
    topologies for large lifts. Volumetric efficiency is ~1 (no clearance).
    """

    kind: str = "turbo"
    eta_max: float = 0.80
    PR_opt: float = 2.5
    k_PR: float = 0.10
    speed_penalty: float = 0.6
    PR_stage_max: float = 3.5
    eta_min: float = 0.3

    def eta_is(self, PR, speed=1.0):
        e = self.eta_max - self.k_PR * math.log(max(PR, 1.0001) / self.PR_opt) ** 2
        return max(self.eta_min, e * self._speed_factor(speed, self.speed_penalty))

    def eta_vol(self, PR, speed=1.0):
        return 1.0


@dataclass
class PolynomialEfficiency(CompressorModel):
    """User-supplied polynomials in PR (e.g. fitted to a data sheet).

    eta_is = sum(c_i PR^i), clipped to [eta_min, eta_cap]; same for eta_vol.
    """

    kind: str = "polynomial"
    coeffs_is: list = field(default_factory=lambda: [0.55, 0.06, -0.008])
    coeffs_vol: list = field(default_factory=lambda: [0.95, -0.01])
    speed_penalty: float = 0.2
    eta_min: float = 0.3
    eta_cap: float = 0.9

    def eta_is(self, PR, speed=1.0):
        e = sum(c * PR ** i for i, c in enumerate(self.coeffs_is))
        return min(self.eta_cap, max(self.eta_min, e * self._speed_factor(speed, self.speed_penalty)))

    def eta_vol(self, PR, speed=1.0):
        return min(1.0, max(0.2, sum(c * PR ** i for i, c in enumerate(self.coeffs_vol))))


_MODELS = {"constant": ConstantEfficiency, "screw": ScrewCompressor, "piston": PistonCompressor,
           "turbo": TurboCompressor, "polynomial": PolynomialEfficiency}


def make_compressor(spec: dict | CompressorModel | float | None) -> CompressorModel:
    """Build a compressor model from a dict ``{"kind": "screw", ...}``, a float (constant eta_is) or None."""
    if spec is None:
        return ConstantEfficiency()
    if isinstance(spec, CompressorModel):
        return spec
    if isinstance(spec, (int, float)):
        return ConstantEfficiency(eta_is_design=float(spec))
    spec = dict(spec)
    kind = spec.pop("kind", "constant")
    if kind not in _MODELS:
        raise ValueError(f"unknown compressor kind {kind!r}; choose from {sorted(_MODELS)}")
    return _MODELS[kind](**spec)
