"""Frozen section 3 plant geometry, measured shape and guarded cycle adapter."""
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
from hthp.cycle import CycleSpec, SensibleStream, solve_cycle
from hthp.cycle.topologies.single_stage import SingleStage


@dataclass(frozen=True)
class Plant:
    D: float = 1.0
    r: float = 1.5
    h: float = 1.4
    T: float = 120.0
    S: float = 60.0
    b: float = 0.0
    f: float = 0.30
    alpha: float = 1e-6
    u: float = 1.0

    @property
    def volume_m3(self):
        return 1000 * self.h * self.D / (68.9574537092 * (self.T - 60) / 60)

    @property
    def capacity_kW(self):
        return 1000 * self.D * self.r


class UnsupportedCycle(ValueError):
    def __init__(self, record):
        self.record = record
        super().__init__(f'Infeasible cycle at T/S/R={record["T"]}/{record["S"]}/{record["R"]}: '
                         f'{record["violated"]}; constraints={record["constraints"]}')


@lru_cache(maxsize=None)
def cycle_record(T, S, R):
    """Exact calls with approved IHX 0.6; retain every feasibility guard."""
    spec = CycleSpec(
        fluid='R1233zd(E)', Q_sink=1e6, options={'ihx_effectiveness': 0.6},
        sink=SensibleStream(R + 273.15, T + 273.15, fluid='Water', role='sink', p=5e5),
        source=SensibleStream(S + 273.15, S - 10 + 273.15, fluid='Water', role='source', p=5e5),
    )
    defaults = {k: v for k, v in asdict(spec).items() if k not in ('sink', 'source')}
    result = solve_cycle('single_stage', spec)
    return dict(T=T, S=S, R=R, COP=result.COP, feasible=result.feasible,
                violated=result.violated, constraints=result.constraints,
                solve_seconds=result.solve_time, defaults=defaults,
                topology_defaults=SingleStage.OPTIONS)


def feasible_cop(T, S, R):
    record = cycle_record(float(T), float(S), float(R))
    if not record['feasible']:
        raise UnsupportedCycle(record)
    return record['COP']


class PartLoad:
    """Each endpoint uses its own maximum measured QWS; no fitting."""
    def __init__(self, input_dir=None):
        folder = Path(input_dir or HERE.parents[1] / 'data/curves')
        names = ('Raw_mean_WS120WQ60_part_load.csv', 'Raw_mean_IHXopt_8K.csv')
        self.curves = []
        for name in names:
            data = np.genfromtxt(folder / name, names=True, delimiter=';', encoding='utf-8')
            x = data['QWS'] / max(data['QWS'])
            order = np.argsort(x, kind='stable')
            assert np.all(np.diff(x[order]) > 0) and np.all(data['COP'] > 0)
            self.curves.append((x[order], data['COP'][order]))

    def measured_shape(self, x, b):
        """COP shape only. Zero load has no COP and is represented by NaN.

        This function does not assert feasibility of the cycle transfer.
        The two coverage flags use only endpoints with nonzero blend weight.
        """
        x = np.asarray(x, dtype=float)
        if not (0 <= b <= 1) or np.any((x < 0) | (x > 1)):
            raise ValueError('Load fraction and blend must be in [0,1]')
        values = [np.interp(x, axis, cop) for axis, cop in self.curves]
        blended = (1 - b) * values[0] + b * values[1]
        extended = np.zeros(x.shape, dtype=bool)
        interpolated = np.zeros(x.shape, dtype=bool)
        for weight, (axis, _) in zip((1 - b, b), self.curves):
            if weight:
                extended |= (x > 0) & (x < axis[0])
                at_knot = np.any(np.isclose(x[..., None], axis, rtol=0, atol=1e-14), axis=-1)
                interpolated |= (x >= axis[0]) & ~at_knot
        return np.where(x == 0, np.nan, blended), extended, interpolated

    def power(self, plant, heat_kW, return_C=60.0):
        if heat_kW == 0:
            return 0.0, False, False
        if not plant.f * plant.capacity_kW <= heat_kW <= plant.capacity_kW:
            raise ValueError('Positive heat command outside stable-load bounds')
        # Check the anchor even at its own coordinates: cancelling an infeasible
        # COP with itself would silently bypass the frozen feasibility condition.
        anchor = feasible_cop(120, 60, 60)
        lift = feasible_cop(plant.T, plant.S, return_C) / anchor
        shape, extended, interpolated = self.measured_shape(heat_kW / plant.capacity_kW, plant.b)
        return float(heat_kW / (shape * lift)), bool(extended), bool(interpolated)
