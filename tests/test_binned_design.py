import numpy as np
from chargeflow.bayes import Problem
from chargeflow.model_average import ModelAverage
from chargeflow.binned_design import BinnedDesign,conditional_bins

def test_bin_mass_and_tails():
    p=conditional_bins(np.array([0.,1e-10,1e-5]),np.array([1e-12,5e-12,1e-7]),1e-12,320)
    assert p.shape==(320,3)
    assert np.all(p>=0)
    np.testing.assert_allclose(p.sum(axis=0),1.)
    assert p[-1,-1]>.99

def test_mutual_information_is_zero_for_identical_predictions():
    a=Problem(np.linspace(-12,-10,5),np.full((5,25),-17.),n_rho=1,n_D=5)
    m=ModelAverage([a,a]);p=m.posterior([]);b=BinnedDesign(m,160)
    np.testing.assert_allclose(b.scores(p),0.,atol=2e-6)

def test_batched_scores_and_nested_refinement():
    a=Problem(np.linspace(-12,-10,5),np.full((5,25),-17.),n_rho=9,n_D=7)
    b=Problem(np.linspace(-12,-10,5),np.full((5,25),-14.),n_rho=9,n_D=7)
    m=ModelAverage([a,b]);p=m.posterior([]);q=m.posterior([(0,2e-12)])
    coarse=BinnedDesign(m,82);fine=BinnedDesign(m,162)
    np.testing.assert_allclose(coarse.scores(np.stack([p,q]))[0],coarse.scores(p)[0],atol=2e-6)
    assert np.all(fine.scores(p)>=coarse.scores(p)-2e-6)
