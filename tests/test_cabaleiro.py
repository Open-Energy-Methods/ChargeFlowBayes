import numpy as np
from scipy.integrate import quad
from chargeflow.cabaleiro import solution,fixed_wall,core_model,eddy_closure


def test_resting_published_case():
    # Published values rounded and not exactly mutually consistent.
    assert abs(solution(3.5)(1.)/11.32-1)<.01
    assert abs(fixed_wall()(0.)-3.5)<.02


def test_core_charge_conservation():
    q=fixed_wall();a,c,p=core_model(q)
    assert abs(a-.74)<.02 and abs(c-4.65)<.1
    assert abs(quad(lambda r:r*(p(r)-q(r)),0,1,points=[a])[0])<1e-8


def test_continuous_profile():
    dt,_=eddy_closure();q=fixed_wall(dt)
    assert abs(q(0)-4.25)<.12 # visually estimated, not experimental
    assert abs(q(1)-11.32)<1e-7
    assert np.all(np.diff(q(np.linspace(0,1,201)))>=0)
    assert min(dt(r) for r in np.linspace(0,1,201))>=0


def test_step_refinement():
    dt,_=eddy_closure()
    assert abs(fixed_wall(dt,max_step=.025)(0)-fixed_wall(dt,max_step=.00625)(0))<1e-5
