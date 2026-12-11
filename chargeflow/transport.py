"""Charge transport across a turbulent pipe (radial direction) and along it.

Mean-field form of the charge balance of Calero et al. (2022, eq. 12),
with the turbulent flux closed by gradient diffusion, D_t = nu_t / Sc_t
(the closure used for the unresolved flux by Calero et al. 2024, eq. 10-11):

    U(r) d rho/dx = (1/r) d/dr [ r (D + D_t) d rho/dr ] - rho / tau.

Boundary conditions: rho = rho_w on the wall (constant wall charge, the
condition used by Calero et al. 2024), symmetry on the axis, rho = 0 at the
pipe inlet. The Lorentz force and the field from the space charge do not
enter the mean momentum balance, so rho is linear in rho_w: every routine here
solves for rho_w = 1 and returns quantities per unit wall charge.

Discretisation: finite volumes in r on a wall-clustered grid (second order),
implicit Euler marching in x on log-spaced stations (first order; the step
count is a convergence parameter).
"""
import numpy as np
from scipy.linalg import solve_banded
from .hydro import PipeFlow, wall_grid, velocity_plus, nut_plus


class ChargeModel:
    """Radial operator for one pipe, fluid and flow condition.

    Parameters
    ----------
    fluid : properties.Fluid
    R : pipe radius (m)
    U : bulk velocity (m/s)
    Sct : turbulent Schmidt number for charge
    damping_power : 2 (van Driest, default) or 1 (cubic near-wall stress test)
    n : number of radial nodes; y1p : first node from the wall in wall units
    scalar_closure : optional exploratory passive-scalar closure; default unchanged
    eddy_function : optional callable (y_plus, R_plus) returning D_t/nu at faces.
        The callable owns all turbulent scaling, including any Schmidt factor.
    """

    def __init__(self, fluid, R, U, Sct=1.0, damping_power=2.0, n=400, y1p=None, laminar_K=None, scalar_closure=None, eddy_function=None):
        self.fluid, self.R, self.U, self.Sct = fluid, R, U, Sct
        self.flow = PipeFlow(U, R, fluid.nu)
        Rp = self.flow.Rp
        lam_p = fluid.debye * self.flow.u_tau / fluid.nu
        if y1p is None:
            y1p = min(1e-3, 0.01 * lam_p)
        y = wall_grid(Rp, n, y1p)                     # wall distance, ascending
        self.yp = y
        self.rp = Rp - y                              # radius, descending (wall first)
        ym = 0.5 * (y[1:] + y[:-1])
        if eddy_function is not None:
            if scalar_closure is not None or laminar_K is not None:
                raise ValueError('eddy_function is mutually exclusive with scalar_closure and laminar_K')
            dt = np.asarray(eddy_function(ym, Rp), dtype=float)
            if dt.shape != ym.shape or not np.isfinite(dt).all() or np.any(dt < 0):
                raise ValueError('eddy_function must return finite nonnegative face diffusivity')
            self.Kf = 1.0 / fluid.Sc + dt
        elif scalar_closure is not None:
            if laminar_K is not None:
                raise ValueError("Choose scalar_closure or laminar_K, not both")
            from .scalar_closure import scalar_eddy_plus
            self.Kf = 1.0 / fluid.Sc + scalar_eddy_plus(ym, Rp, scalar_closure, Sct)
        elif laminar_K is None:
            self.Kf = 1.0 / fluid.Sc + nut_plus(ym, Rp, damping_power) / Sct   # (D + D_t)/nu at faces
        else:
            self.Kf = np.full(len(ym), laminar_K)
        self.Up = velocity_plus(y, Rp)
        self.taup = fluid.tau * self.flow.u_tau ** 2 / fluid.nu
        self._assemble()

    # ------------------------------------------------------------------ grid
    def _assemble(self):
        r = self.rp                                   # r[0] = wall, r[-1] = axis (0)
        rf = 0.5 * (r[1:] + r[:-1])                   # face radii between nodes
        dr = r[:-1] - r[1:]                           # positive spacings
        self.cond = rf * self.Kf / dr                 # face conductances
        V = np.empty_like(r)                          # control-volume r dr
        V[0] = 0.0                                    # wall node is Dirichlet
        V[1:-1] = 0.5 * (rf[:-1] ** 2 - rf[1:] ** 2)
        V[-1] = 0.5 * rf[-1] ** 2
        self.V = V

    def _system(self, extra_diag):
        """Banded matrix for  sum(fluxes) - V rho/tau - extra_diag*rho = rhs."""
        n = len(self.rp)
        ab = np.zeros((3, n))
        c = self.cond
        diag = np.zeros(n)
        diag[1:] -= c                                 # face between i-1 and i, seen from i
        diag[1:-1] -= c[1:]                           # face between i and i+1
        diag[1:] -= self.V[1:] / self.taup + extra_diag[1:]
        ab[1] = diag
        ab[0, 2:] = c[1:]                             # upper: coupling i -> i+1 (i >= 1)
        ab[2, :-1] = c                                # lower: coupling i -> i-1
        ab[1, 0], ab[0, 1] = 1.0, 0.0                 # Dirichlet at the wall
        return ab

    # ------------------------------------------------------------ steady state
    def fully_developed(self):
        """Steady, axially uniform profile rho(r)/rho_w (infinitely long pipe)."""
        n = len(self.rp)
        rhs = np.zeros(n)
        rhs[0] = 1.0
        return solve_banded((1, 1), self._system(np.zeros(n)), rhs)

    # --------------------------------------------------------------- marching
    def march(self, lengths, steps=400, x0=1e-6):
        """Profiles at the requested pipe lengths (m), inlet rho = 0."""
        lengths = np.sort(np.atleast_1d(np.asarray(lengths, dtype=float)))
        xs = np.unique(np.concatenate([[0.0], np.geomspace(x0, lengths[-1], steps), lengths]))
        scale = self.flow.u_tau / self.fluid.nu       # x+ = x u_tau / nu
        rho = np.zeros(len(self.rp))
        out, k = [], 0
        for x_old, x_new in zip(xs[:-1], xs[1:]):
            dxp = (x_new - x_old) * scale
            m = self.V * self.Up / dxp
            ab = self._system(m)
            rhs = -m * rho
            rhs[0] = 1.0
            rho = solve_banded((1, 1), ab, rhs)
            while k < len(lengths) and np.isclose(x_new, lengths[k], rtol=0, atol=1e-12):
                out.append(rho.copy())
                k += 1
        return lengths, np.array(out)

    # ---------------------------------------------------------- diagnostics
    def current(self, rho):
        """Streaming current (A) per unit wall charge (C/m3): 2 pi int U rho r dr."""
        nu, ut = self.fluid.nu, self.flow.u_tau
        integrand = self.Up * rho * self.rp
        return 2 * np.pi * nu ** 2 / ut * np.trapezoid(integrand[::-1], self.rp[::-1])

    def mean_charge(self, rho):
        """Area-mean charge density per unit wall charge."""
        Rp = self.flow.Rp
        return 2.0 / Rp ** 2 * np.trapezoid((rho * self.rp)[::-1], self.rp[::-1])

    def wall_flux(self, rho):
        """Charge flux from the wall into the liquid (C m^-2 s^-1 per unit rho_w),
        from the discrete conductance of the first face."""
        # Total flux through the first face (per radian, wall units) divided by the
        # wall radius gives the flux per unit wall area; u_tau converts to SI because
        # (D + D_t) d rho/dy = nu K+ (u_tau/nu) d rho/dy+.
        return self.cond[0] * (rho[0] - rho[1]) / self.flow.Rp * self.flow.u_tau

    def relaxation_sink(self, rho):
        """Volume-integrated relaxation per unit wall area, (1/(2 pi R)) int rho/tau dA."""
        ut = self.flow.u_tau
        Rp = self.flow.Rp
        integral = np.trapezoid((rho * self.rp)[::-1], self.rp[::-1])   # int rho r+ dr+
        return integral / (self.taup * Rp) * ut


def exchange_velocity(model, rho_fd):
    """Wall exchange velocity k = j_w / (rho_w - <rho>) implied by the fully
    developed radial solution (m/s). This is the physics-derived replacement for
    the assumed k0 (U/3)^0.8 of the v0.1 axial surrogate."""
    return model.wall_flux(rho_fd) / (1.0 - model.mean_charge(rho_fd))
