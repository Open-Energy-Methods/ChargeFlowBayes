"""Finite-grid Bayesian model averaging and joint parameter/model EIG."""
import numpy as np
from scipy.special import logsumexp,xlogy
from .bayes import DESIGNS

class ModelAverage:
    def __init__(self, models):
        if len(models)<2: raise ValueError('at least two models required')
        self.models=models;self.N=models[0].N;self.K=len(models)
        if any(not np.array_equal(m.theta,models[0].theta) for m in models):
            raise ValueError('shared parameter grid required')
        self.mu=np.concatenate([m.mu for m in models],axis=1)
        self.sd=np.concatenate([m.sd for m in models],axis=1)
    def posterior(self,obs):
        lp=np.zeros(self.N*self.K)
        for j,y in obs: lp+=-.5*((y-self.mu[j])/self.sd[j])**2-np.log(self.sd[j])
        return np.exp(lp-logsumexp(lp))
    def marginal(self,p): return p.reshape(self.K,self.N).sum(axis=0)
    def model_mass(self,p): return p.reshape(self.K,self.N).sum(axis=1)
    def eig(self,p,rng,M=48,exclude=()):
        idx=rng.choice(len(p),M,p=p); z=rng.standard_normal(M)
        out=np.full(len(DESIGNS),-np.inf);logp=np.log(np.maximum(p,1e-300))
        for j in range(len(out)):
            if j in exclude: continue
            mu,sd=self.mu[j],self.sd[j]; y=mu[idx]+sd[idx]*z
            ll=-.5*((y[:,None]-mu)/sd)**2-np.log(sd)
            out[j]=np.mean(-.5*z*z-np.log(sd[idx])-logsumexp(ll+logp,axis=1))
        return out
