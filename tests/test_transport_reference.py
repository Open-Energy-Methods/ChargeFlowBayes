import numpy as np
import pytest
from chargeflow.transport_reference import RadialReference, steady_analytic
from chargeflow.transport import ChargeModel
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from chargeflow.hydro import nut_plus, dUdy_plus
from scipy.integrate import cumulative_trapezoid


@pytest.mark.parametrize("reaction_ratio",[.1,1.,10.])
def test_analytic_steady_and_balance(reaction_ratio):
    R=1.;D=1.;tau=1/reaction_ratio**2
    errors=[]
    for n in (33,65,129,257):
        r=np.linspace(0,R,n)
        ref=RadialReference(r,lambda x:1.,lambda x:D,tau)
        c=ref.steady()
        errors.append(np.max(abs(c-steady_analytic(r,R,D,tau))))
        b=ref.balance(c)
        assert b["interior_residual"]<1e-10
        assert b["wall_input"]==pytest.approx(b["relaxation"],rel=1e-8)
    assert np.all(np.log2(np.array(errors[:-1])/errors[1:])>1.8)


def test_constant_coefficient_axial():
    # Long axial distance recovers the independent analytical steady profile.
    r=np.linspace(0,1,129)
    ref=RadialReference(r,lambda x:1.,lambda x:.5,2.)
    c=ref.march([.01,.1,1.,20.])
    assert np.all(c>=-1e-9) and np.all(c<=1+1e-9)
    assert np.min(np.diff(c,axis=0))>=-1e-8
    np.testing.assert_allclose(c[-1],ref.steady(),atol=1e-7)


@pytest.mark.parametrize("U",[2.,4.])
def test_production_comparison(U):
    fluid=OIL
    R=.04
    prod=ChargeModel(fluid,R,U,n=480)
    ut=prod.flow.u_tau
    Rp=prod.flow.Rp
    # Independently integrate the shared constitutive mean-flow law.
    y=np.unique(np.r_[0.,np.geomspace(1e-8,Rp,30000)])
    up=cumulative_trapezoid(dUdy_plus(y,Rp),y,initial=0.)
    velocity=lambda x:ut*np.interp((R-x)*ut/fluid.nu,y,up)
    diffusivity=lambda x:fluid.D+fluid.nu*nut_plus((R-x)*ut/fluid.nu,Rp)
    r=np.unique(np.r_[0.,R-np.geomspace(R*1e-9,R,959),R])
    ref=RadialReference(r,velocity,diffusivity,fluid.tau)
    lengths=[.1,.5,1.]
    c=ref.march(lengths)
    target=np.array([ref.current(a) for a in c])
    errors=[]
    for steps in (120,480,1920):
        _,profiles=prod.march(lengths,steps=steps)
        actual=np.array([prod.current(a) for a in profiles])
        errors.append(np.max(abs(actual/target-1)))
    # This is a preliminary cross-method guardrail, not the 0.5% release gate.
    assert errors[-1]<.03,errors
