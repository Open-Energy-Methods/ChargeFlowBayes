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
