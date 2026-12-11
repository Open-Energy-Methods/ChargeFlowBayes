"""Abedian–Sonin (1982) finite-length low-Debye-gradient/core approximation.

Re-derived from the balance in eq. (72), not the full three-region analytic
solution. Positive D, radius, sublayer thickness, relaxation time and speed.
Requires delta << Debye length and core-dominated charge; see source.
"""
import numpy as np


def core_current(x, radius, speed, D, delta, tau, wall_charge):
    """Return current, asymptotic current, and development length (SI)."""
    if min(radius, speed, D, delta, tau) <= 0 or delta >= radius:
        raise ValueError('positive inputs and delta < radius required')
    x = np.asarray(x, dtype=float)
    if np.any(x < 0):
        raise ValueError('negative axial distance')
    k = 2*D/(radius*delta)
    length = speed/(k+1/tau)
    infinity = np.pi*radius**2*speed*wall_charge*k/(k+1/tau)
    return infinity*(-np.expm1(-x/length)), infinity, length
