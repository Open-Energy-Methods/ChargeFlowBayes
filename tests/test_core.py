import numpy as np
from scipy.integrate import solve_ivp
from chargeflow.physics import current,TAU,R,resting_layer,weak_exact
from chargeflow.inference import grid,predictions,update,eig,eig_tables,entropy

def test_zero_and_limits():
    assert current(3,0,1e-7,.001)==0
    assert current(3,5,0,.001)==0
    assert current(3,5,1e-7,0)==0
    a=2*.001/R
    assert np.isclose(current(3,1e5,1e-7,.001),np.pi*R**2*3*1e-7*a/(a+1/TAU),rtol=1e-12,atol=0)

def test_axial_ode():
    U,L,q,k=3.,12.,1e-7,.001
    a=2*k/R
    sol=solve_ivp(lambda z,y:(a*(q-y)-y/TAU)/U,[0,L],[0],rtol=1e-10,atol=1e-17)
    assert np.isclose(current(U,L,q,k),np.pi*R**2*U*sol.y[0,-1],rtol=1e-8,atol=0)

def test_weak_layer():
    s=resting_layer(qcentre=.001,weak=True); r=np.linspace(1e-7,1,100)
    assert np.max(np.abs(s.sol(r)[0]-weak_exact(r,1,s.y[0,-1])))<1e-10

def test_posterior():
    p=np.array([.5,.5]); assert np.allclose(update(p,np.array([0.,0.]),0),p)
    assert update(p,np.array([0.,1000.]),0)[0]>.999

def test_eig():
    p=np.array([.5,.5]); t=eig_tables(np.array([[0.,0.],[0.,1000.]]))
    e=eig(p,t); assert abs(e[0])<1e-10 and 0<e[1]<=np.log(2)+1e-10

def test_bin_refinement():
    p=np.array([.2,.3,.5]); mu=np.array([[0.,100.,250.]])
    a=eig(p,eig_tables(mu,bins_per_sigma=2))[0]; b=eig(p,eig_tables(mu,bins_per_sigma=8))[0]
    assert 0<=b-a<.02

def test_grid_predictions():
    m=predictions(grid(11)); assert m.shape==(25,121) and np.all(m>=0)
