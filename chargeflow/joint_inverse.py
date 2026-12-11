"""Finite-mixture Bayesian inversion of streaming current.

The closure index is a discrete quadrature approximation, shared by every
measurement in a campaign. All priors on physical log parameters are uniform.
No calibrated electrical closure distribution is claimed.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp, ndtr, xlogy
from .bayes import LOG_RHO_W

def cell_grid(lo,hi,n):
    if not np.isfinite([lo,hi]).all() or hi<=lo or n<2:
        raise ValueError('invalid grid')
    return lo+(np.arange(n)+.5)*(hi-lo)/n

def interval(grid,p):
    """Equal-tail quantiles with piecewise-uniform density within grid cells."""
    h=grid[1]-grid[0]
    return np.interp([.05,.95],np.r_[0,np.cumsum(p)],np.r_[grid[0]-h/2,grid+h/2])

class JointInverse:
    def __init__(self,logD,logG,weights,beta,nr=121,nd=61,sigma_abs=1e-12,s_rel=.05):
        logD=np.asarray(logD,float);logG=np.asarray(logG,float)
        weights=np.asarray(weights,float);beta=np.asarray(beta,float)
        if (logG.ndim!=3 or logG.shape[:2]!=(len(weights),len(logD)) or
            beta.shape!=weights.shape or not len(weights) or np.any(weights<=0) or
            not np.isfinite(logG).all() or not np.isfinite(np.r_[logD,weights,beta,sigma_abs,s_rel]).all()
            or np.any(np.diff(logD)<=0) or sigma_abs<=0 or s_rel<0):
            raise ValueError('invalid forward mixture')
        self.r=cell_grid(*LOG_RHO_W,nr);self.d=cell_grid(logD[0],logD[-1],nd)
        self.weights=weights/weights.sum();self.beta=beta
        self.shape=(len(weights),nr,nd)
        self.prior=np.broadcast_to(self.weights[:,None,None]/(nr*nd),self.shape).copy()
        # Design x closure x wall charge x diffusivity.
        g=np.exp(CubicSpline(logD,logG,axis=1)(self.d))
        self.mu=(g[:,None,:,:]*10**self.r[None,:,None,None]).transpose(3,0,1,2).copy()
        self.sd=np.hypot(sigma_abs,s_rel*self.mu)
        self.logsd=np.log(self.sd)
    def posterior(self,obs):
        lp=np.log(self.prior)
        for j,y in obs:
            lp=lp-.5*((y-self.mu[j])/self.sd[j])**2-self.logsd[j]
        return np.exp(lp-logsumexp(lp))
    def physical(self,p):
        return p.sum(axis=0)
    def summaries(self,p,truth):
        m=self.physical(p);pr=m.sum(axis=1);pd=m.sum(axis=0)
        mean=np.array([pr@self.r,pd@self.d])
        sd=np.sqrt([pr@(self.r-mean[0])**2,pd@(self.d-mean[1])**2])
        bounds=np.stack([interval(self.r,pr),interval(self.d,pd)])
        corr=np.sum(m*(self.r[:,None]-mean[0])*(self.d[None,:]-mean[1]))/np.prod(sd)
        pc=p.sum(axis=(1,2));mb=pc@self.beta
        bsort=np.argsort(self.beta);bcdf=np.cumsum(pc[bsort])
        bb=self.beta[bsort][np.minimum(np.searchsorted(bcdf,[.05,.95]),len(pc)-1)]
        return dict(mean=mean.tolist(),err=(mean-truth).tolist(),sd=sd.tolist(),bounds90=bounds.tolist(),
                    covered90=((truth>=bounds[:,0])&(truth<=bounds[:,1])).tolist(),
                    width90=np.diff(bounds,axis=1).ravel().tolist(),corr=float(corr),
                    beta_mean=float(mb),beta_bounds90=bb.tolist(),
                    beta_sd=float(np.sqrt(pc@(self.beta-mb)**2)),
                    closure_ess=float(1/np.sum(pc**2)),
                    physical_information=float(np.log(m.size)+np.sum(xlogy(m,m))))
    def predictive(self,p,j,y):
        z=(y-self.mu[j])/self.sd[j]
        with np.errstate(divide='ignore'):
            logpdf=logsumexp(np.log(p)-.5*z*z-self.logsd[j]-.5*np.log(2*np.pi))
        return float(np.sum(p*ndtr(z))),float(logpdf+np.log(1e-12))
