"""Fully developed turbulent pipe flow from a mixing-length closure.

Wall units: y+ = y u_tau / nu, R+ = u_tau R / nu, U+ = U / u_tau.
Total shear stress in a pipe is linear in radius, so with eta = y/R

    (1 + nu_t+) dU+/dy+ = 1 - eta,      nu_t+ = l+^2 dU+/dy+,

which gives dU+/dy+ = 2(1-eta) / (1 + sqrt(1 + 4 l+^2 (1-eta))).

Mixing length: Nikuradse's pipe distribution with van Driest damping,
    l = R [0.14 - 0.08(1-eta)^2 - 0.06(1-eta)^4] (1 - exp(-y+/A+)),  A+ = 26.
Near the wall l -> 0.4 y (1 - exp(-y+/A+)). This is a standard textbook RANS
closure; it is used here because it is cheap and transparent, not because it is
the best available turbulence model.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

A_PLUS = 26.0


def mixing_length_sq(yp, Rp, damping_power=2.0, A=A_PLUS):
    """l+^2 with damping (1 - exp(-y+/A))^damping_power.

    damping_power = 2 is standard van Driest (nu_t ~ y^4 at the wall);
    damping_power = 1 gives nu_t ~ y^3 and is used only as a model-form
    stress test for the charge eddy diffusivity.
    """
    yp = np.asarray(yp, dtype=float)
    eta = np.clip(yp / Rp, 0.0, 1.0)
    nik = Rp * (0.14 - 0.08 * (1 - eta) ** 2 - 0.06 * (1 - eta) ** 4)
    return nik ** 2 * (-np.expm1(-yp / A)) ** damping_power


def dUdy_plus(yp, Rp):
    eta = np.clip(np.asarray(yp, dtype=float) / Rp, 0.0, 1.0)
    l2 = mixing_length_sq(yp, Rp)
    return 2.0 * (1 - eta) / (1.0 + np.sqrt(1.0 + 4.0 * l2 * (1 - eta)))


def nut_plus(yp, Rp, damping_power=2.0):
    """Eddy viscosity in wall units, nu_t / nu."""
    return mixing_length_sq(yp, Rp, damping_power) * dUdy_plus(yp, Rp)


def wall_grid(Rp, n=400, y1p=1e-4):
    """Nodes from the wall (y+=0) to the axis (y+=R+), geometric stretching."""
    lo, hi = 1.0 + 1e-12, 1.5
    for _ in range(200):
        r = 0.5 * (lo + hi)
        s = y1p * (r ** (n - 1) - 1) / (r - 1)
        lo, hi = (r, hi) if s < Rp else (lo, r)
    d = y1p * r ** np.arange(n - 1)
    y = np.concatenate([[0.0], np.cumsum(d)])
    return y * (Rp / y[-1])


def velocity_plus(yp, Rp, refine=8):
    """U+ at the nodes yp (ascending from the wall), integrating dU+/dy+ on a
    refined copy of the grid with the trapezoidal rule."""
    yp = np.asarray(yp, dtype=float)
    fine = np.concatenate([np.linspace(a, b, refine, endpoint=False) for a, b in zip(yp[:-1], yp[1:])] + [yp[-1:]])
    g = dUdy_plus(fine, Rp)
    U = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(fine))])
    return U[::refine]


def bulk_velocity_plus(Rp, n=600):
    y = wall_grid(Rp, n, 1e-3)
    U = velocity_plus(y, Rp)
    r = Rp - y
    return 2.0 * np.trapezoid(U * r, y) / Rp ** 2   # (2/R^2) int U r dr, dr = -dy


def reynolds_bulk(Rp):
    """Re based on diameter and bulk velocity, Re = 2 R+ U_b+."""
    return 2.0 * Rp * bulk_velocity_plus(Rp)


@lru_cache(maxsize=4096)
def friction_factor_model(Re):
    """Darcy friction factor predicted by this closure at bulk Reynolds number Re."""
    Rp = brentq(lambda x: reynolds_bulk(x) - Re, 5.0, 1e5, xtol=1e-10)
    return 8.0 / bulk_velocity_plus(Rp) ** 2, Rp


def blasius(Re):
    """Blasius smooth-pipe correlation f = 0.3164 Re^-1/4."""
    return 0.3164 * Re ** -0.25


def prandtl_smooth(Re):
    """Prandtl (von Karman-Nikuradse) smooth-pipe law 1/sqrt f = 2.0 log10(Re sqrt f) - 0.8."""
    return brentq(lambda f: 1 / np.sqrt(f) - 2.0 * np.log10(Re * np.sqrt(f)) + 0.8, 1e-4, 1.0)


class PipeFlow:
    """Mean flow for a pipe of radius R carrying a fluid at bulk velocity U."""

    def __init__(self, U, R, nu):
        self.U, self.R, self.nu = float(U), float(R), float(nu)
        self.Re = 2 * R * U / nu
        if self.Re < 4000:
            raise ValueError(f"Re = {self.Re:.0f} is not turbulent; this closure needs Re >= 4000")
        self.f, self.Rp = friction_factor_model(self.Re)
        self.u_tau = self.Rp * nu / R
