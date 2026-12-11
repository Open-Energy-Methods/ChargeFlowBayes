import numpy as np
from scipy.integrate import solve_ivp
from chargeflow.abedian_limit import core_current

def test_balance_against_independent_ode():
    a,U,D,delta,tau,qw=.04,3.,1e-10,1e-5,160.,1e-4
    x=np.array([0.,1.,30.,100.,1000.]); I,Iinf,L=core_current(x,a,U,D,delta,tau,qw)
    s=solve_ivp(lambda x,q:(2*D/(a*delta)*(qw-q)-q/tau)/U,(0,1000),[0.],t_eval=x,rtol=1e-10,atol=1e-15)
    np.testing.assert_allclose(I,s.y[0]*np.pi*a*a*U,rtol=1e-7,atol=1e-16)
    assert np.isclose(core_current(L,a,U,D,delta,tau,qw)[0]/Iinf,1-np.exp(-1))

def test_conductivity_and_sign_limits():
    a,U,D,delta,qw=.04,3.,1e-10,1e-5,1e-4
    _,Iinf,L=core_current(1,a,U,D,delta,1e15,qw)
    assert np.isclose(Iinf,np.pi*a*a*U*qw)
    assert np.isclose(L,U*a*delta/(2*D))
    assert core_current(1,a,U,D,delta,160,-qw)[0]<0
