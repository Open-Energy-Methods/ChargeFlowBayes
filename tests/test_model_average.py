import numpy as np
from chargeflow.bayes import Problem
from chargeflow.model_average import ModelAverage

def test_identical_models_recover_single_model_and_equal_odds():
    p=Problem(np.linspace(-12,-10,5),np.full((5,25),-17.),n_rho=9,n_D=7)
    a=ModelAverage([p,p]); obs=[(0,1e-12),(4,2e-12)]; q=a.posterior(obs)
    np.testing.assert_allclose(a.marginal(q),p.posterior(obs),atol=1e-14)
    np.testing.assert_allclose(a.model_mass(q),[.5,.5],atol=1e-14)
    scores=a.eig(q,np.random.default_rng(8),M=8,exclude=[0]);assert np.isneginf(scores[0]);assert np.isfinite(scores[1:]).all()

def test_model_posterior_matches_manual_likelihood():
    p=Problem(np.linspace(-12,-10,5),np.full((5,25),-17.),n_rho=9,n_D=7)
    b=Problem(np.linspace(-12,-10,5),np.full((5,25),-15.),n_rho=9,n_D=7)
    a=ModelAverage([p,b]);y=1e-11;q=a.posterior([(0,y)])
    w=np.concatenate([np.exp(p.loglik(0,y)),np.exp(b.loglik(0,y))]);w/=w.sum();np.testing.assert_allclose(q,w)
