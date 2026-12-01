"""Verification of the v0.2 physics core (gate G1) and published-number checks.

Each test states what it checks against: a published value, an exact solution,
a textbook correlation, or an internal consistency identity.
"""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import i0e, i1e

from chargeflow.properties import (
    BENZENE_CALERO2022, BENZENE_CALERO2022_N0, BENZENE_CALERO2024,
    MINERAL_OIL_ZDANOWSKI2020, debye_length, debye_length_from_ions,
    conductivity_from_ions, stokes_einstein)
from chargeflow.hydro import friction_factor_model, prandtl_smooth, blasius, wall_grid, velocity_plus
from chargeflow.transport import ChargeModel, exchange_velocity

MO = MINERAL_OIL_ZDANOWSKI2020
R_PIPE = 0.04


# ---------------------------------------------------------------- published values
def test_benzene_2024_debye_length_and_diffusivity():
    # Calero et al. (2024): D = 1.8e-10 from Stokes-Einstein with d = 4 nm; lambda_D ~ 5.73e-5 m
    D = stokes_einstein(298.23, 874.0 * 6.95e-7, 4e-9)
    assert D == pytest.approx(1.8e-10, rel=2e-3)
    assert BENZENE_CALERO2024.debye == pytest.approx(5.73e-5, rel=2e-3)


def test_benzene_2022_conductivity_and_debye_length():
    # Calero et al. (2022): n0 chosen so that sigma ~ 1.1e-12 S/m; lambda_D = 2.02e-4 m for
    # the laminar test, where D is multiplied by 100 and sigma follows eq. 11 (lambda unchanged).
    b = BENZENE_CALERO2022
    assert b.sigma == pytest.approx(1.1e-12, rel=2e-3)
    lam_test = debye_length(b.eps, 100 * b.D, conductivity_from_ions(100 * b.D, BENZENE_CALERO2022_N0, b.T))
    assert lam_test == pytest.approx(2.02e-4, rel=5e-3)        # reproduces 2.0255e-4 (0.27 %)
    assert debye_length_from_ions(b.eps, b.T, BENZENE_CALERO2022_N0) == pytest.approx(lam_test, rel=1e-12)


def test_mineral_oil_relaxation_time():
    # Zdanowski (2020) Table 1: eps_r = 2.20, sigma = 1.22e-13 S/m  ->  tau = 159.67 s
    assert MO.tau == pytest.approx(159.666, rel=1e-5)


# ------------------------------------------------------------------- hydrodynamics
@pytest.mark.parametrize("Re", [5455.0, 1e4, 21818.0, 5e4, 1e5])
def test_friction_factor_against_smooth_pipe_laws(Re):
    f, _ = friction_factor_model(Re)
    tol = 0.09 if Re < 1e4 else 0.04          # mixing-length closures degrade at low Re
    assert abs(f / prandtl_smooth(Re) - 1) < tol
    assert abs(f / blasius(Re) - 1) < 0.08


def test_log_law_region():
    Rp = 1000.0
    y = wall_grid(Rp, 600, 1e-3)
    U = velocity_plus(y, Rp)
    for yp in (30.0, 100.0):
        assert np.interp(yp, y, U) == pytest.approx(np.log(yp) / 0.41 + 5.0, rel=0.04)


# ------------------------------------------------------------------ charge transport
@pytest.mark.parametrize("ratio", [5.0, 50.0])
def test_exact_bessel_solution_and_second_order_convergence(ratio):
    """Constant diffusivity K: rho/rho_w = I0(r/l)/I0(R/l), l = sqrt(K tau)."""
    base = ChargeModel(MO, R_PIPE, 3.0, n=50)
    Rp, taup = base.flow.Rp, base.taup
    Kp = (Rp / ratio) ** 2 / taup
    ell = np.sqrt(Kp * taup)
    errs = []
    for n in (100, 200, 400):
        m = ChargeModel(MO, R_PIPE, 3.0, n=n, y1p=0.2 * Rp / n, laminar_K=Kp)
        rho = m.fully_developed()
        exact = i0e(m.rp / ell) / i0e(Rp / ell) * np.exp(m.rp / ell - Rp / ell)
        errs.append(np.max(np.abs(rho - exact)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.85)
    a = Rp / ell
    assert m.mean_charge(rho) == pytest.approx(2 * i1e(a) / (a * i0e(a)), rel=1e-3)


def test_discrete_and_quadrature_charge_conservation():
    m = ChargeModel(MO, R_PIPE, 3.0)
    rho = m.fully_developed()
    # discrete identity: flux through the first face = sum of control-volume sinks
    assert m.cond[0] * (rho[0] - rho[1]) == pytest.approx(np.sum(m.V[1:] * rho[1:]) / m.taup, rel=1e-9)
    # independent quadrature of the sink agrees with the wall flux
    assert m.wall_flux(rho) == pytest.approx(m.relaxation_sink(rho), rel=5e-3)


def test_long_pipe_march_recovers_fully_developed_state():
    m = ChargeModel(MO, R_PIPE, 3.0)
    rho_fd = m.fully_developed()
    _, prof = m.march([20 * 3.0 * MO.tau], steps=800)
    assert m.current(prof[0]) == pytest.approx(m.current(rho_fd), rel=1e-6)


def test_axial_step_convergence():
    m = ChargeModel(MO, R_PIPE, 3.0)
    L = [0.5, 2.0, 5.0, 12.0, 30.0]
    _, a = m.march(L, steps=600)
    _, b = m.march(L, steps=2400)
    Ia = np.array([m.current(p) for p in a])
    Ib = np.array([m.current(p) for p in b])
    assert np.max(np.abs(Ia / Ib - 1)) < 2e-3


def test_current_is_monotone_in_length_and_velocity():
    L = [0.5, 2.0, 5.0, 12.0, 30.0]
    prev = None
    for U in (1.5, 3.0, 6.0):
        m = ChargeModel(MO, R_PIPE, U)
        _, prof = m.march(L, steps=600)
        I = np.array([m.current(p) for p in prof])
        assert np.all(np.diff(I) > 0)
        if prev is not None:
            assert np.all(I > prev)
        prev = I


def test_exchange_velocity_is_a_wall_layer_property():
    """k must not depend on the relaxation time when transport resistance sits at the wall."""
    fl = replace(MO, D=MO.nu / 1000.0)
    ks = []
    for s in (1.0, 10.0, 100.0):
        m = ChargeModel(replace(fl, sigma=fl.sigma / s), R_PIPE, 3.0)
        ks.append(exchange_velocity(m, m.fully_developed()))
    assert max(ks) / min(ks) - 1 < 5e-3


@pytest.mark.parametrize("Sc", [100.0, 1000.0, 3000.0])
@pytest.mark.parametrize("U", [1.5, 3.0, 6.0])
def test_wall_transfer_against_chilton_colburn(Sc, U):
    """Textbook benchmark: Chilton-Colburn analogy k = U (f/8) Sc^(-2/3), stated for
    0.6 < Sc < 3000. The closure agrees to within 25 % there (Re 5.5e3-2.2e4).
    Mineral oil has Sc ~ 4e6, far outside any correlation, so this checks the closure
    only where it can be checked."""
    m = ChargeModel(replace(MO, D=MO.nu / Sc), R_PIPE, U, n=500)
    k = exchange_velocity(m, m.fully_developed())
    k_cc = U * (m.flow.f / 8.0) * Sc ** (-2.0 / 3.0)
    assert 0.78 < k / k_cc < 1.27
