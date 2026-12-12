import numpy as np
import pytest
from chargeflow.targeted_design import channel_scores,TargetedDesign
from chargeflow.joint_inverse import JointInverse
from scipy.special import xlogy

def test_grouped_information_matches_explicit_joint():
    rng=np.random.default_rng(42);p=rng.random((3,4,5));p/=p.sum()
    c=rng.random((3,4,5,7)).astype(np.float32);c/=c.sum(axis=-1,keepdims=True)
    a=p[...,None]*c
    def mi(joint):
        a=joint.reshape(-1,7);return np.sum(xlogy(a,a)-xlogy(a,a.sum(axis=1,keepdims=True))-xlogy(a,a.sum(axis=0)))
    np.testing.assert_allclose(channel_scores(p,c),[mi(a),mi(a.sum(axis=0)),mi(a.sum(axis=(0,1)))],atol=2e-6)

def test_closure_only_information_not_physical_information():
    p=np.full((2,3,4),1/24);c=np.zeros((2,3,4,2),np.float32)
    c[0,:,:,0]=1;c[1,:,:,1]=1
    np.testing.assert_allclose(channel_scores(p,c),[np.log(2),0,0],atol=2e-6)

def test_diffusivity_only_channel_and_data_processing():
    p=np.full((2,3,4),1/24);c=np.broadcast_to(np.eye(4,dtype=np.float32),(2,3,4,4))
    np.testing.assert_allclose(channel_scores(p,c),np.log(4),atol=2e-6)

def test_nested_quantization_and_excluded_sites():
    d=np.linspace(-12,-10,5);g=np.random.default_rng(4).normal(-14,.3,(2,5,3))
    m=JointInverse(d,g,[.5,.5],[-.2,0],nr=9,nd=7)
    a=TargetedDesign(m,34).scores(m.prior,exclude=[1])
    b=TargetedDesign(m,66,False).scores(m.prior,exclude=[1])
    assert np.isneginf(a[:,1]).all()
    assert np.all(b[:,[0,2]]>=a[:,[0,2]]-2e-6)
    assert np.all(np.diff(a[:,[0,2]],axis=0)<=2e-6)


def test_archived_targeted_pilot_integrity_and_replay():
    import hashlib,json
    from pathlib import Path
    from scripts.audit_targeted_design import integrity,paired_targets
    from scripts.targeted_design_study import build_model,assess
    root=Path(__file__).resolve().parents[1];p=root/'results/targeted_design'
    s=json.loads((p/'study.json').read_text());truth=integrity(s)
    assert hashlib.sha256((p/'forward.npz').read_bytes()).hexdigest()==s['forward_sha256']
    assert hashlib.sha256((root/'results/joint_inverse/forward.npz').read_bytes()).hexdigest()==s['source_forward_sha256']
    assert s['overlap_max_relative']<1e-3
    with np.load(p/'forward.npz') as z:
        assert z['bank'].shape==(16,5,13,25)
        np.testing.assert_array_equal(z['designs'],s['designs'])
        np.testing.assert_allclose(z['weights'],s['beta_weights'])
        m=build_model(z['logD'],z['bank'],z['beta'],z['weights'],16,81,41)
        for name in s['summary']:
            r=next(r for r in s['rows'] if r['scenario']==name and r['seed']==5 and r['arm']=='diffusivity_adaptive')
            v=assess(m,truth[name,5],r['arm'],r['chosen'])
            for k in ('mean','sd','bounds90','holdout_logscore','holdout_pit'):
                np.testing.assert_allclose(v[k],r[k],rtol=1e-7,atol=1e-9)
    for name,arms in s['paired'].items():
        for key,v in arms.items():
            a,b=key.split(' minus ')
            rr=lambda arm:sorted([r for r in s['rows'] if r['scenario']==name and r['arm']==arm],key=lambda r:r['seed'])
            d=np.asarray([r['err'] for r in rr(a)])**2-np.asarray([r['err'] for r in rr(b)])**2
            np.testing.assert_allclose(d.mean(axis=0),v['mean'],atol=1e-12)
    assert len(paired_targets(s))==3


def test_refinement_regret_and_near_ties():
    from scripts.audit_targeted_design import compare
    base=np.array([[[.4,.3,np.nan],[.3,.2,np.nan],[.2,.1,np.nan]]])
    ref=np.array([[[.4,.41,np.nan],[.3,.2,np.nan],[.1,.11,np.nan]]])
    r=compare(base,ref)
    assert r['joint']['changed']==1 and r['joint']['max_regret_nats']==pytest.approx(.01)
    assert r['physical']['changed']==0 and r['physical']['max_regret_nats']==0
    assert r['diffusivity']['reference_gap_nats'][0]==pytest.approx(.01)


def test_archived_combined_refinement_audit():
    import hashlib,json
    from pathlib import Path
    from scripts.audit_targeted_design import compare,paired_targets,integrity,histories
    root=Path(__file__).resolve().parents[1];p=root/'results/targeted_design'
    s=json.loads((p/'study.json').read_text());a=json.loads((p/'refinement_audit.json').read_text())
    assert hashlib.sha256((p/'study.json').read_bytes()).hexdigest()==a['source_sha256']
    expected=histories(integrity(s))
    assert json.loads(json.dumps(expected))==a['histories']
    assert len(expected)==7
    scores={k:np.asarray(v,dtype=float) for k,v in a['scores'].items()}
    for v in scores.values():
        assert v.shape==(7,3,25) and np.isnan(v[:,:,18]).all()
        assert np.nanmin(v)>=-1e-5 and np.nanmax(np.diff(v,axis=1))<=1e-5
        for i,h in enumerate(expected):
            for j,_ in h['obs']:assert np.isnan(v[i,:,j]).all()
    for name,x,y in [('base_to_combined','base','combined'),('base_to_combined_bins','base','combined_bins'),('combined_to_combined_bins','combined','combined_bins')]:
        v=compare(scores[x],scores[y])
        for k,r in v.items():
            for f,value in r.items():np.testing.assert_allclose(value,a['comparisons'][name][k][f],atol=1e-12)
    for n,v in paired_targets(s).items():
        for arm,r in v.items():
            for k,value in r.items():np.testing.assert_allclose(value,a['paired_targets'][n][arm][k],atol=1e-12)
