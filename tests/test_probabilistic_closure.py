import numpy as np
import pytest
from chargeflow.probabilistic_closure import ClosureGP,coordinates
from chargeflow.scalar_closure import scalar_eddy_plus

def fit():
    y=np.geomspace(.2,100,24);x=coordinates(y,200,1,'UIH')
    return ClosureGP().fit(x,np.full(len(x),.15),np.repeat('a',len(x)))

def test_posterior_matches_direct_gaussian_conditioning():
    m=fit();q=coordinates([1,5,50],200,1,'UIH')
    k=m.kernel(m.x,m.x)+m.case_kernel(m.x,m.x,m.ids,m.ids)+m.nugget**2*np.eye(len(m.x))
    cross=m.kernel(m.x,q)
    a,c=m.predict(q,full=True)
    np.testing.assert_allclose(a,cross.T@np.linalg.solve(k,np.full(len(m.x),.15)),atol=1e-12)
    expected=m.kernel(q,q)-cross.T@np.linalg.solve(k,cross)+m.case_kernel(q,q,np.zeros(3),np.zeros(3))+m.nugget**2*np.eye(3)
    np.testing.assert_allclose(c,expected,atol=1e-12)
    np.testing.assert_allclose(m.predict(q)[1]**2,np.diag(c),atol=1e-12)
    assert np.linalg.eigvalsh(c).min()>0

def test_cubic_wall_and_axis_symmetry():
    m=fit();y=np.array([0.,1e-6,2e-6]);d,_=m.diffusivity(y,200,1,'UIH')
    assert d[0]==0 and d[2]/d[1]==pytest.approx(8,rel=1e-5)
    # Difference to axis scales quadratically in distance.
    a,_=m.diffusivity([199.98,199.99,200],200,1,'UIH')
    assert abs(a[0]-a[2])<1e-5*a[2]

def test_uncertainty_components_and_extrapolation_gate():
    m=fit();q=coordinates([1,10],200,1,'UIH')
    _,s=m.predict(q);_,latent=m.predict(q,False,False)
    np.testing.assert_allclose(s*s-latent*latent,m.case_amp**2+m.nugget**2)
    with pytest.raises(ValueError):m.diffusivity([1],200,3.93e6,'UIH')
    with pytest.raises(ValueError):m.diffusivity([1],200,1,'CHF')
    assert np.isfinite(m.diffusivity([1],200,3.93e6,'UIH',True)[0]).all()

def test_case_discrepancy_independent_between_cases():
    m=fit();x=m.x[:2]
    k=m.case_kernel(x,x,np.array(['a','b']),np.array(['a','b']))
    assert k[0,1]==0 and k[0,0]==pytest.approx(m.case_amp**2)

def test_invalid_coordinates_and_prior():
    with pytest.raises(ValueError):coordinates([-1],200,1,'UIH')
    with pytest.raises(ValueError):ClosureGP(nugget=0)
