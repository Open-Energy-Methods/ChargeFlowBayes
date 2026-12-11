"""Explicit thermal-to-charge transfer hypotheses, not a calibrated oil posterior."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from .scalar_closure import scalar_eddy_plus
from .probabilistic_closure import coordinates

def wall_coordinate(y,Rp):
    return np.log10(1+np.asarray(y)* (1-np.asarray(y)/(2*Rp)))

def cubic_layer(Sc,a):
    """Planar, constant-flux cubic asymptote: crossover and dimensionless resistance."""
    if min(Sc,a)<=0:raise ValueError('positive inputs required')
    delta=(1/(Sc*a))**(1/3)
    return delta,2*np.pi/(3*np.sqrt(3))*Sc*delta

def sample_reference(model,Rp,Pr,forcing,n,seed,knots=96):
    """Joint smooth log correction draws; no white observation nugget.
    One fresh reference-case residual per draw, shared in subsequent transfer.
    """
    if not model.domain(Rp,Pr,forcing):raise ValueError('reference outside training bounds')
    q=np.linspace(0,np.log10(1+Rp/2),knots)
    z=10**q-1
    y=2*z/(1+np.sqrt(np.maximum(0,1-2*z/Rp)))
    y=np.minimum(y,Rp)
    mu,cov=model.predict(coordinates(y,Rp,Pr,forcing),include_case=True,include_nugget=False,full=True)
    eig,V=np.linalg.eigh(cov)
    if eig.min()<-1e-8:raise ValueError('non-PSD posterior covariance')
    rng=np.random.default_rng(seed)
    draws=mu+rng.standard_normal((n,knots))@(V*np.sqrt(np.maximum(eig,0))).T
    return q,mu,draws

class TransferredClosure:
    """A smooth positive cubic wall law plus reference log correction and transfer drift.

    beta is an assumed log10 coefficient drift per decade of molecular Sc above
    the reference Pr, localized toward the wall over 10 wall units. The same
    realization is reused across operating conditions. No GP call at oil Sc.
    """
    def __init__(self,q,correction,Sc,Pr_ref,beta=0.):
        q=np.asarray(q,float);correction=np.asarray(correction,float)
        if (q.ndim!=1 or q.shape!=correction.shape or len(q)<4 or q[0]!=0 or
            not np.isfinite(np.r_[q,correction,Sc,Pr_ref,beta]).all() or
            np.any(np.diff(q)<=0) or min(Sc,Pr_ref)<=0 or Sc<Pr_ref):
            raise ValueError('invalid transfer assumptions or reference grid')
        self.spline=CubicSpline(q,correction,extrapolate=False)
        self.qmax=q[-1];self.shift=beta*np.log10(Sc/Pr_ref)
        self.a=.459/19.2**2*10**(correction[0]+self.shift)
    def __call__(self,y,Rp):
        y=np.asarray(y,float)
        if not np.isfinite(y).all() or Rp<=0 or np.any((y<0)|(y>Rp)):
            raise ValueError('invalid wall coordinates')
        q=wall_coordinate(y,Rp)
        if np.any(q>self.qmax+1e-12):raise ValueError('outside reference radial extent')
        z=y*(1-y/(2*Rp))
        return scalar_eddy_plus(y,Rp,'scalar_cubic')*10**(self.spline(np.minimum(q,self.qmax))+self.shift*np.exp(-z/10))
    def crossover(self,Sc,Rp):
        return brentq(lambda y:float(self(y,Rp))-1/Sc,0,min(1.,Rp/2),xtol=1e-13)
