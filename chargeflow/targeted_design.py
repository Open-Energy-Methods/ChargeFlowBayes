"""Target-specific information gain for a discrete observation channel.

Physical and D utilities marginalize latent closure identity before computing
information. Continuous likelihood is retained for posterior updates.
"""
import numpy as np
from .binned_design import conditional_bins,entropy

OBJECTIVES=('joint','physical','diffusivity')

def channel_scores(p,c,h=None):
    """p=(K,R,D), c=(K,R,D,B); returns MI for three nested targets.

    H(Y|target) = H(target,Y)-H(target), using unnormalized group masses.
    """
    p=np.asarray(p,dtype=float);c=np.asarray(c)
    if c.shape[:-1]!=p.shape:raise ValueError('channel shape mismatch')
    # Float32 channel storage; double precision reductions for information.
    # Grouping over K retains the correlations between R and D.
    a=np.einsum('krd,krdb->rdb',p.astype(np.float32),c,dtype=np.float32,optimize=False).astype(float)
    a=np.maximum(a,0.)
    py=a.sum(axis=(0,1));hy=entropy(py)
    prd=p.sum(axis=0);pd=prd.sum(axis=0)
    d_y=a.sum(axis=0)
    if h is None:h=entropy(c,axis=-1)
    return np.array([hy-np.sum(p*h),
                     hy-np.sum(entropy(a,axis=-1))+entropy(prd.ravel()),
                     hy-np.sum(entropy(d_y,axis=-1))+entropy(pd)])

class TargetedDesign:
    def __init__(self,model,bins=98,cache=True):
        self.model=model;self.bins=bins;self.cache={} if cache else None
    def channel(self,j):
        if self.cache is not None and j in self.cache:return self.cache[j]
        m=self.model
        c=conditional_bins(m.mu[j].ravel(),m.sd[j].ravel(),1e-12,self.bins).T
        c=np.ascontiguousarray(c.reshape(*m.shape,self.bins),dtype=np.float32)
        h=entropy(c,axis=-1).astype(float)
        if self.cache is not None:self.cache[j]=(c,h)
        return c,h
    def scores(self,p,exclude=()):
        out=np.full((3,len(self.model.mu)),-np.inf)
        for j in range(len(self.model.mu)):
            if j in exclude:continue
            c,h=self.channel(j);out[:,j]=channel_scores(p,c,h)
        return out
