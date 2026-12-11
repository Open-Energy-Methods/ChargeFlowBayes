"""Gaussian-process correction of a positive cubic scalar diffusivity.

A fixed-hyperparameter research baseline, not a calibrated experimental model.
All log diffusivities are base 10. A correlated case discrepancy is separate
from the shared latent correction; held-out cases get a fresh discrepancy.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from .scalar_closure import scalar_eddy_plus


def coordinates(y, Rp, Pr, forcing):
    y=np.atleast_1d(np.asarray(y,float))
    if (not np.isfinite(y).all() or not np.isfinite([Rp,Pr]).all()
            or min(Rp,Pr)<=0 or np.any((y<0)|(y>Rp)) or forcing not in ('UIH','CHF')):
        raise ValueError('invalid pipe/forcing coordinates')
    z=y*(1-y/(2*Rp))
    return np.column_stack([np.log10(1+z),np.full(len(y),np.log10(Pr)),
                            np.full(len(y),np.log10(Rp)),np.full(len(y),forcing=='CHF')])


class ClosureGP:
    """Fixed GP prior; covariance in log10 diffusivity correction units.

    Shared RBF correction plus independent case-specific radial GP.
    Nugget represents unresolved numerical/model residual, not DNS error bars.
    The coordinate z has zero derivative at the axis and is O(y) at the wall.
    """
    def __init__(self, amplitude=.4, lengths=(.65,.85,.65), forcing_corr=.7,
                 case_amp=.10, nugget=.025):
        self.amplitude=float(amplitude); self.lengths=np.asarray(lengths,float)
        self.forcing_corr=float(forcing_corr);self.case_amp=float(case_amp);self.nugget=float(nugget)
        if (self.lengths.shape!=(3,) or np.any(self.lengths<=0) or
            not np.isfinite(np.r_[self.lengths,amplitude,forcing_corr,case_amp,nugget]).all() or
            min(amplitude,nugget)<=0 or case_amp<0 or not 0<=forcing_corr<=1):
            raise ValueError('invalid GP hyperparameters')

    def kernel(self,x,z):
        d=(x[:,None,:3]-z[None,:,:3])/self.lengths
        return self.amplitude**2*np.exp(-.5*np.sum(d*d,axis=2))*np.where(
            x[:,None,3]==z[None,:,3],1.,self.forcing_corr)

    def case_kernel(self,x,z,ids,jds):
        d=(x[:,None,0]-z[None,:,0])/self.lengths[0]
        return self.case_amp**2*np.exp(-.5*d*d)*(ids[:,None]==jds[None,:])

    def fit(self,x,target,case_ids):
        x=np.asarray(x,float);target=np.asarray(target,float);ids=np.asarray(case_ids)
        if x.ndim!=2 or x.shape[1]!=4 or target.shape!=(len(x),) or ids.shape!=(len(x),) or not len(x) or not np.isfinite(x).all() or not np.isfinite(target).all():
            raise ValueError('invalid training data')
        self.x=x.copy();self.ids=ids.copy()
        k=self.kernel(x,x)+self.case_kernel(x,x,ids,ids)
        k.flat[::len(x)+1]+=self.nugget**2
        self.factor=cho_factor(k,lower=True)
        self.alpha=cho_solve(self.factor,target)
        return self

    def predict(self,x,include_case=True,include_nugget=True,full=False):
        """Posterior for a NEW case. Shared GP plus optional fresh case residual."""
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():
            raise ValueError('invalid query')
        k=self.kernel(self.x,x)
        mean=k.T@self.alpha
        v=solve_triangular(self.factor[0],k,lower=True)
        if full:
            cov=self.kernel(x,x)-v.T@v
            if include_case:
                cov+=self.case_kernel(x,x,np.zeros(len(x)),np.zeros(len(x)))
            if include_nugget:cov.flat[::len(x)+1]+=self.nugget**2
            cov=(cov+cov.T)/2
            return mean,cov
        var=self.amplitude**2-np.sum(v*v,axis=0)
        if include_case:var+=self.case_amp**2
        if include_nugget:var+=self.nugget**2
        return mean,np.sqrt(np.maximum(var,0))

    def domain(self,Rp,Pr,forcing):
        """Axis-aligned training bounds within the same forcing, not a hull test."""
        rows=self.x[self.x[:,3]==(forcing=='CHF')]
        if len(rows)==0:return False
        q=np.log10([Pr,Rp]); lo=rows[:,1:3].min(axis=0); hi=rows[:,1:3].max(axis=0)
        return bool(np.all(q>=lo-1e-10)&np.all(q<=hi+1e-10))

    def diffusivity(self,y,Rp,Pr,forcing,allow_extrapolation=False):
        """Positive posterior median and log10 SD; strict domain gate by default."""
        if not allow_extrapolation and not self.domain(Rp,Pr,forcing):
            raise ValueError('outside same-forcing training parameter bounds')
        mean,sd=self.predict(coordinates(y,Rp,Pr,forcing))
        return scalar_eddy_plus(np.atleast_1d(y),Rp,'scalar_cubic')*10**mean,sd
