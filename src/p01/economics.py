"""Protocol section 3 real-euro investment arithmetic, independent of dispatch."""
import numpy as np


def capital(plant, hp_EUR_kW=300.0, tank_USD_m3=1250.0):
    return (1000 * plant.D * (plant.r - 1) * hp_EUR_kW,
            plant.volume_m3 * 0.90 * tank_USD_m3)


def investment(annual_savings, delta_hp, tank):
    a = np.asarray(annual_savings, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Finite nonempty chronological annual savings required')
    if delta_hp < 0 or tank < 0:
        raise ValueError('Incremental capital must be nonnegative')
    sequence = a[np.arange(40) % len(a)]
    discount = 1.05 ** -np.arange(1, 41, dtype=float)
    F = discount.sum()
    Hfactor = 1 + discount[24] - .40 * discount[39] + .02 * F
    Kfactor = 1 + .02 * F
    pv = float(discount @ sequence)
    cash = -delta_hp - tank
    payback = 0.0 if cash == 0 else None
    cashflows = []
    for year, saving in enumerate(sequence, 1):
        replacement = delta_hp if year == 25 else 0.0
        opening = cash - replacement
        operating = saving - .02 * (delta_hp + tank)
        cash = opening + operating
        cashflows.append((year, float(saving), float(replacement), float(operating), float(cash)))
        if payback is None and operating > 0 and opening < 0 <= cash:
            payback = year - 1 + (-opening) / operating
    return dict(annual_saving_EUR=float(a.mean()), annual_min_EUR=float(a.min()),
                annual_max_EUR=float(a.max()), NPV_EUR=pv - Hfactor * delta_hp - Kfactor * tank,
                breakeven_tank_EUR=(pv - Hfactor * delta_hp) / Kfactor,
                simple_payback_years=payback,
                payback_status='recovered' if payback is not None else 'not recovered within 40 years',
                delta_hp_EUR=float(delta_hp), tank_EUR=float(tank),
                F=float(F), Hfactor=float(Hfactor), Kfactor=float(Kfactor),
                discounted_saving_EUR=pv, cashflows=cashflows)


def report_periods(years, direct_bills, project_bills, delta_hp, tank):
    years = np.asarray(years, dtype=int)
    direct, project = np.asarray(direct_bills, dtype=float), np.asarray(project_bills, dtype=float)
    if not (years.shape == direct.shape == project.shape) or len(set(years)) != len(years):
        raise ValueError('One direct/project bill per distinct year required')
    order = np.argsort(years)
    years, direct, project = years[order], direct[order], project[order]
    periods = [(str(y), years == y) for y in years]
    periods += [('full_sequence', np.ones(len(years), dtype=bool)), ('without_2022', years != 2022)]
    rows = []
    for label, mask in periods:
        if not mask.any():
            continue
        result = investment(direct[mask] - project[mask], delta_hp, tank)
        result.pop('cashflows')
        rows.append(dict(period=label, years=','.join(map(str, years[mask])),
                         direct_bill_EUR=float(direct[mask].mean()),
                         project_bill_EUR=float(project[mask].mean()), **result))
    return rows
