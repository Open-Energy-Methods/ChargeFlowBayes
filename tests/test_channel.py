import numpy as np
import pytest
from chargeflow.channel import Channel, streamfunction_faces


def flow(ch):
    x=np.arange(ch.nx)*ch.dx
    y=np.arange(ch.ny+1)*ch.dy
    psi=np.sin(2*np.pi*x[:,None]/(ch.nx*ch.dx))*np.sin(np.pi*y[None,:]/(ch.ny*ch.dy))**2
    return streamfunction_faces(psi,ch.dx,ch.dy)


def test_discrete_conservation():
    ch=Channel(24,16,2.,1.,.04,3.,wall=(.7,1.2))
    u,v=flow(ch)
    c=np.random.default_rng(42).uniform(0,1.2,(24,16))
    b=ch.balance(c,u,v)
    assert abs(b["residual"])<1e-11
    q=ch.step(c,u,v,ch.stable_dt(u,v))
    assert q.min()>=0 and q.max()<=1.2


def test_reject_bad_velocity():
    ch=Channel(8,8,2.,1.,.1,2.)
    u,v=flow(ch)
    v[0,0]=1.
    with pytest.raises(ValueError,match="wall penetration"):
        ch.validate_velocity(u,v)
    u,v=flow(ch)
    u[0,0]+=1.
    with pytest.raises(ValueError,match="solenoidal"):
        ch.validate_velocity(u,v)


def test_steady_reaction_diffusion():
    errors=[]
    for n in (16,32,64,128):
        ch=Channel(4,n,2.,1.,.1,2.)
        u=np.zeros((4,n));v=np.zeros((4,n+1))
        # Independently solve the transverse discrete steady equations.
        from scipy.linalg import solve_banded
        a=ch.D/ch.dy**2
        ab=np.zeros((3,n))
        ab[0,1:]=a;ab[2,:-1]=a
        ab[1]=-2*a-1/ch.tau
        ab[1,[0,-1]]=-3*a-1/ch.tau
        rhs=np.zeros(n);rhs[[0,-1]]=-2*a
        c=solve_banded((1,1),ab,rhs)
        field=np.tile(c,(4,1))
        assert np.max(abs(ch.rhs(field,u,v)))<1e-10
        y=(np.arange(n)+.5)*ch.dy
        ell=np.sqrt(ch.D*ch.tau)
        exact=np.cosh((y-.5)/ell)/np.cosh(.5/ell)
        errors.append(np.max(abs(c-exact)))
    assert np.all(np.log2(np.array(errors[:-1])/errors[1:])>1.8)


def test_constant_advection():
    ch=Channel(16,12,2.,1.,.1,2.,wall=(1.,1.))
    u,v=flow(ch)
    c=np.ones((16,12))
    np.testing.assert_allclose(ch.rhs(c,u,v),-.5,atol=1e-12)
