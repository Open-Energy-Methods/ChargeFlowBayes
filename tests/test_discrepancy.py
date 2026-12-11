import numpy as np
from scipy.special import ndtr
from chargeflow.bayes import Problem
from chargeflow.model_average import ModelAverage
from chargeflow.discrepancy import DiscrepancyAverage,DiagnosticDesign

def models():
    g=np.linspace(-12,-10,5);a=Problem(g,np.full((5,25),-17.),n_rho=9,n_D=7);b=Problem(g,np.full((5,25),-14.),n_rho=9,n_D=7)
    return [a,b]

def test_zero_scale_matches_bma():
    m=models();a=DiscrepancyAverage(m,(0.,),(1.,));b=ModelAverage(m);obs=[(0,2e-10),(2,3e-10)];p=a.posterior(obs)
    np.testing.assert_allclose(p,b.posterior(obs),atol=1e-12)
    np.testing.assert_allclose(a.marginal(p)[0],b.marginal(p),atol=1e-12)

def test_scale_prior_and_likelihood_update():
    a=DiscrepancyAverage(models());p=a.prior
    np.testing.assert_allclose(a.scale_mass(p)[0],[.6,.3,.1])
    y=2e-10;j=2;z=(y-a.mu[j])/a.sd[j];w=p*np.exp(-.5*z*z)/a.sd[j];q=a.update(p,j,y)[0]
    np.testing.assert_allclose(q,w/w.sum());assert np.isclose(q.sum(),1.)
    assert np.isclose(a.cdf(p,j,y)[0],p@ndtr(z));assert np.isclose(a.predictive_logpdf(p,j,y)[0],np.log(w.sum()/np.sqrt(2*np.pi)))

def test_predictive_cdf_bounds_and_monotonicity():
    a=DiscrepancyAverage(models());v=np.linspace(np.min(a.mu[0]-12*a.sd[0]),np.max(a.mu[0]+12*a.sd[0]),101);p=np.tile(a.prior,(len(v),1));c=a.cdf(p,0,v)
    assert c[0]<1e-12 and c[-1]>1-1e-12;assert np.all(np.diff(c)>=0)

def test_diagnostic_information_bounds_and_zero_case():
    a=DiscrepancyAverage(models());d=DiagnosticDesign(a,82);joint,info=d.scores(a.prior);weighted,info2=d.scores(a.prior,2.)
    np.testing.assert_allclose(weighted,joint+2*info);np.testing.assert_allclose(info,info2)
    assert np.all(info>=0) and np.all(info<=joint+1e-5) and np.all(info<=-.6*np.log(.6)-.4*np.log(.4)+1e-5)
    b=DiscrepancyAverage(models(),(0.,),(1.,));_,i=DiagnosticDesign(b,82).scores(b.prior);np.testing.assert_array_equal(i,0.)

def test_diagnostic_information_direct_contingency():
    a=DiscrepancyAverage(models());d=DiagnosticDesign(a,82);_,info=d.scores(a.prior);c=d.conditional[0];cut=a.K*a.N;z=np.stack([c[:,:cut]@a.prior[:cut],c[:,cut:]@a.prior[cut:]])
    from scipy.special import xlogy
    mi=np.sum(xlogy(z,z)-xlogy(z,z.sum(axis=0))-xlogy(z,z.sum(axis=1,keepdims=True)))
    np.testing.assert_allclose(info[0,0],mi,atol=2e-6)
