"""Deterministic mutual information for a quantized Gaussian observation.
Inference uses continuous observations; only the design utility is quantized.
"""
import numpy as np
from scipy.special import ndtr, xlogy

def conditional_bins(mu,sd,sigma_abs,bins):
    edges=sigma_abs*np.sinh(np.linspace(-4.,14.,bins-1))
    cdf=ndtr((edges[:,None]-mu[None,:])/sd[None,:])
    return np.diff(cdf,axis=0,prepend=0.,append=1.)

def entropy(p,axis=-1):
    return -np.sum(xlogy(p,p),axis=axis)

class BinnedDesign:
    def __init__(self,model,bins=320):
        self.conditional=[];self.h=[]
        for mu,sd in zip(model.mu,model.sd):
            c=conditional_bins(mu,sd,model.models[0].sigma_abs,bins)
            self.h.append(entropy(c,axis=0));self.conditional.append(np.asarray(c,dtype=np.float32,order='C'))
    def scores(self,p):
        p=np.atleast_2d(p);p32=p.astype(np.float32)
        return np.stack([entropy(np.maximum(p32@c.T,0.),axis=1)-p@h for c,h in zip(self.conditional,self.h)],axis=1)
