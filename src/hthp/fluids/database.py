"""Working-fluid metadata for high-temperature heat pumps.

Thermophysical data (critical point etc.) always come from CoolProp at run time.
This table only adds what CoolProp does not hold reliably: aliases, the fluid
class, the ASHRAE 34 safety class and a short note on typical HTHP use.

GWP values are read from CoolProp (``GWP100``) when available. Treat them as
indicative; regulatory work should cite the IPCC AR5/AR6 table directly.
Safety classes are listed only where they are well established; ``None`` means
"not assigned / check the data sheet".

Candidates follow the HTHP fluid discussions in the literature base
(Arpagaus et al. 2018 market/refrigerant review, ``L0010``; the working-fluid
"technology portfolio" review, ``L0074``); IDs refer to
``literature/literature_master.csv``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import CoolProp.CoolProp as CP


@dataclass(frozen=True)
class FluidInfo:
    name: str                 # CoolProp name
    family: str               # HFO, HCFO, HC, natural, HFC, siloxane, aromatic, ...
    safety: str | None        # ASHRAE 34 class (A1, A2L, A3, B1, B2L, ...)
    note: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    cycle_types: tuple[str, ...] = ("subcritical",)


_FLUIDS: list[FluidInfo] = [
    # --- low-GWP synthetic fluids widely tested in HTHPs (sink 100-160 C)
    FluidInfo("R1233zd(E)", "HCFO", "A1", "Most common HTHP fluid for 100-160 C sinks", ("R1233zdE", "R1233zd")),
    FluidInfo("R1234ze(Z)", "HFO", "A2L", "Sinks up to ~140 C", ("R1234zeZ",)),
    FluidInfo("R1336mzz(Z)", "HFO", "A1", "Sinks up to ~160 C; low pressure", ("R1336mzzZ",)),
    FluidInfo("R1336mzz(E)", "HFO", "A1", "Higher pressure isomer", ("R1336mzzE",)),
    FluidInfo("R1234ze(E)", "HFO", "A2L", "Low-temperature stage / cascades, transcritical > 109 C", ("R1234zeE",), ("subcritical", "transcritical")),
    FluidInfo("R1234yf", "HFO", "A2L", "Low-temperature stage", ("R1234yf",), ("subcritical", "transcritical")),
    FluidInfo("R1243zf", "HFO", "A2L", "Low-temperature stage"),
    FluidInfo("Novec649", "fluoroketone", None, "Very low pressure, very high temperature", ("NOVEC649", "FK-5-1-12")),
    # --- HFCs (reference / legacy)
    FluidInfo("R245fa", "HFC", "B1", "Legacy HTHP reference fluid (high GWP)"),
    FluidInfo("R245ca", "HFC", None, "Legacy"),
    FluidInfo("R365mfc", "HFC", None, "Legacy, flammable"),
    FluidInfo("R134a", "HFC", "A1", "Reference fluid for < 90 C", (), ("subcritical", "transcritical")),
    FluidInfo("R152a", "HFC", "A2", "Medium GWP"),
    FluidInfo("R236fa", "HFC", "A1", "Very high GWP"),
    FluidInfo("R123", "HCFC", "B1", "Phased out; reference only"),
    # --- hydrocarbons
    FluidInfo("R600", "HC", "A3", "n-Butane, sinks up to ~140 C", ("Butane", "n-Butane")),
    FluidInfo("R600a", "HC", "A3", "Isobutane", ("Isobutane",)),
    FluidInfo("R601", "HC", "A3", "n-Pentane, sinks up to ~180 C", ("Pentane", "n-Pentane")),
    FluidInfo("R601a", "HC", "A3", "Isopentane", ("Isopentane",)),
    FluidInfo("R290", "HC", "A3", "Propane; low-temperature stage", ("Propane",), ("subcritical", "transcritical")),
    FluidInfo("R1270", "HC", "A3", "Propylene", ("Propylene",)),
    FluidInfo("Neopentane", "HC", None, ""),
    FluidInfo("Cyclopentane", "HC", "A3", "Sinks > 180 C"),
    FluidInfo("n-Hexane", "HC", None, "Very high temperature"),
    FluidInfo("DimethylEther", "ether", "A3", "", ("DME", "RE170")),
    # --- natural fluids
    FluidInfo("Water", "natural", "A1", "R718: open MVR, closed cycles > 150 C, steam generation", ("R718", "H2O", "Steam")),
    FluidInfo("Ammonia", "natural", "B2L", "R717: up to ~90-100 C single stage, high pressure", ("R717", "NH3")),
    FluidInfo("CO2", "natural", "A1", "R744: transcritical, large-glide sinks", ("R744",), ("transcritical",)),
    FluidInfo("Acetone", "organic", None, "Experimental very-high-temperature fluid"),
    FluidInfo("Toluene", "aromatic", None, "Very high temperature (ORC-type fluid)"),
    FluidInfo("MM", "siloxane", None, "Hexamethyldisiloxane, very high temperature"),
    # --- gases for reversed Brayton cycles
    FluidInfo("Air", "gas", "A1", "Reversed Brayton cycle", (), ("brayton",)),
    FluidInfo("Nitrogen", "gas", "A1", "Reversed Brayton cycle", ("N2",), ("brayton",)),
    FluidInfo("Argon", "gas", "A1", "Reversed Brayton cycle", ("Ar",), ("brayton",)),
    FluidInfo("Helium", "gas", "A1", "Reversed Brayton cycle", ("He",), ("brayton",)),
]

_BY_NAME = {f.name.upper(): f for f in _FLUIDS}
_ALIASES = {a.upper(): f.name for f in _FLUIDS for a in f.aliases}


def resolve_name(name: str) -> str:
    """Map aliases (R718, R744, NH3, ...) to the CoolProp fluid name.

    Unknown names, ``INCOMP::`` incompressibles and ``&``-joined REFPROP mixtures
    are passed through unchanged.
    """
    key = name.strip().upper()
    if key in _BY_NAME:
        return _BY_NAME[key].name
    if key in _ALIASES:
        return _ALIASES[key]
    return name.strip()


def info(name: str) -> FluidInfo:
    n = resolve_name(name)
    return _BY_NAME.get(n.upper(), FluidInfo(n, "unknown", None))


def gwp100(name: str) -> float | None:
    try:
        v = CP.PropsSI("GWP100", resolve_name(name))
        return None if v != v or v < 0 else float(v)   # NaN / -inf guards
    except Exception:
        return {"Water": 0.0, "Ammonia": 0.0, "Air": 0.0, "Nitrogen": 0.0, "Helium": 0.0}.get(resolve_name(name))


def list_fluids(family: str | None = None, cycle_type: str | None = None) -> list[str]:
    out = []
    for f in _FLUIDS:
        if family and f.family != family:
            continue
        if cycle_type and cycle_type not in f.cycle_types:
            continue
        out.append(f.name)
    return out


def table() -> list[dict]:
    """Metadata + critical point for every listed fluid (for docs / screening)."""
    rows = []
    for f in _FLUIDS:
        try:
            tc = CP.PropsSI("Tcrit", f.name) - 273.15
            pc = CP.PropsSI("pcrit", f.name) / 1e5
        except Exception:
            tc = pc = float("nan")
        rows.append({"fluid": f.name, "family": f.family, "safety": f.safety, "T_crit_C": round(tc, 2),
                     "p_crit_bar": round(pc, 2), "GWP100": gwp100(f.name), "note": f.note})
    return rows
