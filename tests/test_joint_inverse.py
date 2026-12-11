import numpy as np
import pytest
from scipy.special import logsumexp, ndtr
from chargeflow.joint_inverse import JointInverse,interval

def model():
    d=np.linspace(-12,-10,5);g=np.zeros((2,5,2))
    g[0,:,0]=-15;g[0,:,1]=-14;g[1]=g[0]+.5
    return JointInverse(d,g,[.25,.75],[-.2,0],nr=21,nd=11)

def test_joint_posterior_matches_direct_likelihood():
    a=model();p=a.posterior([(0,2e-10),(1,3e-10)])
    lp=np.log(a.prior)
    for j,y in [(0,2e-10),(1,3e-10)]:
        lp+=-.5*((y-a.mu[j])/a.sd[j])**2-np.log(a.sd[j])
    np.testing.assert_allclose(p,np.exp(lp-logsumexp(lp)),atol=1e-14)
    assert p.sum()==pytest.approx(1)
    np.testing.assert_allclose(a.posterior([]),a.prior)

def test_identical_closures_retain_prior_odds():
    d=np.linspace(-12,-10,5);g=np.full((2,5,2),-15.)
    a=JointInverse(d,g,[.25,.75],[-.2,0],nr=21,nd=11)
    p=a.posterior([(0,2e-10)])
    np.testing.assert_allclose(p.sum(axis=(1,2)),[.25,.75])
    b=JointInverse(d,g[:1],[1],[0],nr=21,nd=11)
    np.testing.assert_allclose(a.physical(p),b.physical(b.posterior([(0,2e-10)])))

def test_predictive_density_and_interval():
    a=model();p=a.posterior([(0,2e-10)]);y=3e-10
    pit,lp=a.predictive(p,1,y);z=(y-a.mu[1])/a.sd[1]
    assert pit==pytest.approx(np.sum(p*ndtr(z)))
    assert np.exp(lp)==pytest.approx(np.sum(p*np.exp(-z*z/2)/(np.sqrt(2*np.pi)*a.sd[1]))*1e-12)
    np.testing.assert_allclose(interval(a.r,np.full(len(a.r),1/len(a.r))),[-5.85,-3.15])

def test_closure_is_shared_across_observations():
    a=model();p=a.posterior([(0,2e-10)])
    w=p*np.exp(-.5*((3e-10-a.mu[1])/a.sd[1])**2)/a.sd[1];w/=w.sum()
    np.testing.assert_allclose(w,a.posterior([(0,2e-10),(1,3e-10)]),atol=1e-14)
