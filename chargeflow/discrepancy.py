"""Finite-grid discrepancy-scale model and quantized diagnostic design.

Independent zero-mean model-error residuals conditional on a common scale.
This is not a correlated structural discrepancy model.
"""
import numpy as np
from scipy.special import logsumexp, ndtr
from .binned_design import conditional_bins, entropy


class DiscrepancyAverage:
    def __init__(self, models, scales=(0., .10, .25), weights=(.60,.30,.10)):
        if len(models)<1 or any(not np.array_equal(m.theta,models[0].theta) for m in models):
            raise ValueError('shared nonempty parameter grid required')
        self.models=models; self.N=models[0].N; self.K=len(models)
        self.scales=np.asarray(scales,dtype=float); w=np.asarray(weights,dtype=float)
        if len(w)!=len(self.scales) or np.any(w<=0) or not np.isclose(w.sum(),1) or np.any(self.scales<0) or self.scales[0]!=0 or np.any(self.scales[1:]<=0):
            raise ValueError('scales must start at zero followed by positive values; weights sum to one')
        self.S=len(w)
        mu=np.concatenate([m.mu for m in models],axis=1)
        sd=np.concatenate([m.sd for m in models],axis=1)
        self.mu=np.tile(mu,(1,self.S))
        self.sd=np.concatenate([np.hypot(sd,s*mu) for s in self.scales],axis=1)
        self.prior=np.repeat(w/(self.K*self.N),self.K*self.N)
    def update(self,p,j,y):
        p=np.atleast_2d(p); y=np.atleast_1d(y)
        with np.errstate(divide='ignore'):
            lp=np.log(p)-.5*((y[:,None]-self.mu[j])/self.sd[j])**2-np.log(self.sd[j])
        return np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
    def posterior(self,obs):
        p=self.prior.copy()
        for j,y in obs: p=self.update(p,j,y)[0]
        return p
    def marginal(self,p): return np.asarray(p).reshape(-1,self.S,self.K,self.N).sum(axis=(1,2))
    def scale_mass(self,p): return np.asarray(p).reshape(-1,self.S,self.K*self.N).sum(axis=2)
    def cdf(self,p,j,y):
        return np.sum(np.atleast_2d(p)*ndtr((np.atleast_1d(y)[:,None]-self.mu[j])/self.sd[j]),axis=1)
    def predictive_logpdf(self,p,j,y):
        with np.errstate(divide='ignore'):
            return logsumexp(np.log(np.atleast_2d(p))-.5*((np.atleast_1d(y)[:,None]-self.mu[j])/self.sd[j])**2-np.log(self.sd[j])-.5*np.log(2*np.pi),axis=1)


class DiagnosticDesign:
    """U = I(theta,model,scale;Y) + weight * I(scale>0;Y).

    This is a joint-state utility, not marginal parameter EIG. The second
    term prioritizes discriminating zero vs positive discrepancy scale.
    """
    def __init__(self,model,bins=160):
        self.model=model; self.conditional=[]; self.h=[]
        for mu,sd in zip(model.mu,model.sd):
            c=conditional_bins(mu,sd,model.models[0].sigma_abs,bins)
            self.h.append(entropy(c,axis=0)); self.conditional.append(c.astype(np.float32))
    def scores(self,p,weight=0.):
        p=np.atleast_2d(p); p32=p.astype(np.float32); cut=self.model.K*self.model.N
        mass=p[:,:cut].sum(axis=1); out=[]; diag=[]
        for c,h in zip(self.conditional,self.h):
            pred=np.maximum(p32@c.T,0.)
            hp=entropy(pred,axis=1); joint=hp-p@h
            if self.model.S==1:
                info=np.zeros(len(p))
            else:
                a=np.maximum(p32[:,:cut]@c[:,:cut].T,0.)
                b=np.maximum(p32[:,cut:]@c[:,cut:].T,0.)
                # H(Y)-H(Y|Z) via sub-probability entropy.
                info=hp-entropy(a,axis=1)-entropy(b,axis=1)+entropy(np.column_stack([mass,1-mass]).clip(0,1),axis=1)
                info=np.maximum(info,0.)
            out.append(joint+weight*info); diag.append(info)
        return np.stack(out,axis=1),np.stack(diag,axis=1)
