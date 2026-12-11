"""Passive-scalar mixing benchmark and optional exploratory scalar closure.

Pirozzoli (2023), JFM 965 A7, eqs. 3.5, 3.7, 3.23-25.
The inner law is extended here with a smooth centreline coordinate; this
extension is ours, not a published full-pipe formula.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from .hydro import nut_plus, dUdy_plus


def scalar_eddy_plus(y, Rp, closure='nominal', sct=1.0):
    """Dimensionless turbulent scalar diffusivity, D_t/nu."""
    y = np.asarray(y, dtype=float)
    if Rp <= 0 or sct <= 0 or np.any((y < 0) | (y > Rp)):
        raise ValueError('Require positive radius, Schmidt number and in-pipe y')
    if closure in ('nominal', 'cubic'):
        return nut_plus(y, Rp, 2.0 if closure == 'nominal' else 1.0) / sct
    if closure == 'scalar_cubic':
        # Inner law k_theta*y*(1-exp(-y/A_theta))**2; replace y by a
        # smooth outer coordinate to ensure zero derivative at the axis.
        z = y * (1 - y / (2 * Rp))
        return 0.459 * z * (-np.expm1(-z / 19.2)) ** 2 / sct
    if closure == 'molecular':
        return np.zeros_like(y)
    raise ValueError(f'Unknown closure {closure}')


def scalar_nusselt(Rp, Pr, forcing='UIH', closure='nominal', n=8193, sct=1.0):
    """Mean passive scalar balance at prescribed friction Reynolds number.

    UIH: total outward heat flux = r/R; CHF: flux = integral_0^r U s ds /
    (r/R * integral_0^R U s ds), from the thermally developed energy balance.
    Wall units: theta'(y+) = flux / (1/Pr + alpha_t+).
    Uses the existing mean velocity closure for all scalar closures.
    """
    if Pr <= 0 or Rp <= 0 or n < 3:
        raise ValueError('Invalid Pr, Rp or mesh')
    y = Rp * np.linspace(0, 1, n)**3
    r = 1 - y / Rp
    U = cumulative_trapezoid(dUdy_plus(y, Rp), y, initial=0)
    w = U * r
    if forcing == 'UIH':
        flux = r
    elif forcing == 'CHF':
        integ = -cumulative_trapezoid(w[::-1], y[::-1], initial=0)[::-1]
        flux = np.divide(integ, r * integ[0], out=np.zeros_like(r), where=r>0)
    else:
        raise ValueError('Only UIH and CHF are implemented')
    theta = cumulative_trapezoid(flux / (1/Pr + scalar_eddy_plus(y, Rp, closure, sct)), y, initial=0)
    tm = np.trapezoid(w*theta,y)/np.trapezoid(w,y)
    return float(2*Rp*Pr/tm)
