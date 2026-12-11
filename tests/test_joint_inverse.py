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


def test_archived_joint_study_pairing_and_metrics():
    import hashlib,json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    path=root/'results/joint_inverse'
    s=json.loads((path/'study.json').read_text())
    assert hashlib.sha256((path/'forward.npz').read_bytes()).hexdigest()==s['forward_sha256']
    assert hashlib.sha256((root/'results/high_schmidt/study.json').read_bytes()).hexdigest()==s['high_schmidt_sha256']
    assert len(s['truth_cases'])==180 and len(s['rows'])==720
    assert len(s['sites'])==len(set(s['sites']))==6 and s['sites'][-1]==s['holdout']==18
    truths={(r['scenario'],r['seed']):r for r in s['truth_cases']}
    assert len(truths)==180
    assert len({(r['scenario'],r['seed'],r['arm']) for r in s['rows']})==720
    for r in s['rows']:
        t=truths[r['scenario'],r['seed']]
        np.testing.assert_array_equal(r['truth'],t['truth'])
        assert len(t['observations'])==len(t['true_current'])==6
        assert np.isfinite(t['observations']).all() and (np.asarray(t['true_current'])>0).all()
        assert r['beta_truth']==t['beta_truth']
        np.testing.assert_allclose(np.asarray(r['mean'])-r['truth'],r['err'],atol=1e-12)
        b=np.asarray(r['bounds90']);truth=np.asarray(r['truth'])
        np.testing.assert_array_equal((b[:,0]<=truth)&(truth<=b[:,1]),r['covered90'])
        np.testing.assert_allclose(b[:,1]-b[:,0],r['width90'],atol=1e-12)
        assert 0<=r['holdout_pit']<=1
    for scenario,arms in s['summary'].items():
        for arm,v in arms.items():
            rows=[r for r in s['rows'] if r['scenario']==scenario and r['arm']==arm]
            assert len(rows)==60 and {r['seed'] for r in rows}==set(range(60))
            np.testing.assert_allclose(np.sqrt(np.mean(np.asarray([r['err'] for r in rows])**2,axis=0)),v['rmse'])
            np.testing.assert_allclose(np.mean([r['covered90'] for r in rows],axis=0),v['coverage90'])
            np.testing.assert_allclose(np.mean([r['width90'] for r in rows],axis=0),v['width90'])
            assert np.mean([r['holdout_logscore'] for r in rows])==pytest.approx(v['holdout_logscore'])
            assert np.mean([.05<=r['holdout_pit']<=.95 for r in rows])==pytest.approx(v['holdout_coverage90'])
            if arm=='joint' and scenario!='excluded_quartic':
                assert np.mean([r['beta_covered90'] for r in rows])==pytest.approx(v['beta_coverage90'])
        a=sorted([r for r in s['rows'] if r['scenario']==scenario and r['arm']=='joint'],key=lambda r:r['seed'])
        for arm,v in s['paired'][scenario].items():
            b=sorted([r for r in s['rows'] if r['scenario']==scenario and r['arm']==arm],key=lambda r:r['seed'])
            d=np.column_stack([np.asarray([r['err'] for r in a])**2-np.asarray([r['err'] for r in b])**2,
                 np.asarray([r['holdout_logscore'] for r in a])-np.asarray([r['holdout_logscore'] for r in b])])
            np.testing.assert_allclose(d.mean(axis=0),v['mean'],atol=1e-12)
    assert max(r['interpolation_max_rel'] for r in s['table_checks'])<1e-5
    assert max(r['refinement_max_rel'] for r in s['table_checks'])<.003
    for v in s['sensitivity'].values():assert len(v['rows'])==12


def test_archived_joint_forward_table_and_selected_posterior_replay():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    s=json.loads((root/'results/joint_inverse/study.json').read_text())
    with np.load(root/'results/joint_inverse/forward.npz') as z:
        bank=z['bank'];d=z['logD'];beta=z['beta'];w=z['weights']
        assert bank.shape==(16,5,13,6)
        assert np.isfinite(bank).all()
        np.testing.assert_array_equal(z['sites'],s['sites'])
        np.testing.assert_allclose(beta,s['beta_nodes']);np.testing.assert_allclose(w,s['beta_weights'])
        assert w.sum()==pytest.approx(1) and w@beta==pytest.approx(-.1)
        assert w@((beta+.1)**2)==pytest.approx(.01)
        archive=json.loads((root/'results/high_schmidt/study.json').read_text())
        np.testing.assert_array_equal(z['draws'],archive['reference_draws'][:16])
        a=JointInverse(d,bank.reshape(-1,13,6),np.tile(w/16,16),np.tile(beta,16))
        for t in s['truth_cases']:
            if t['seed']!=15:continue
            r=next(r for r in s['rows'] if r['scenario']==t['scenario'] and r['seed']==15 and r['arm']=='joint')
            p=a.posterior(enumerate(t['observations'][:5]));v=a.summaries(p,np.asarray(t['truth']))
            for k in ('mean','sd','bounds90','beta_mean','beta_sd','corr'):
                np.testing.assert_allclose(v[k],r[k],rtol=1e-7,atol=1e-9)
            np.testing.assert_allclose(a.predictive(p,5,t['observations'][5]),[r['holdout_pit'],r['holdout_logscore']],rtol=1e-7,atol=1e-9)
