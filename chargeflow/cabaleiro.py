"""Independent nonlinear diffuse-layer benchmark (Cabaleiro et al., ESA 2018).
Not the linear constant-conductivity v0.2 forward model. See docs/BENCHMARK.md.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from .hydro import blasius

RE = 4000.
RELAXATION = 180.
QW = 11.32


def solution(q0, dt=lambda r: 0., rtol=1e-9, max_step=.025):
    """Regular initial-value form of eq. 9; F=-r psi', F'=r q."""
    r0=1e-7
    def rhs(r,z):
        q,F=z
        return [np.hypot(1.,q)*F/(r*(1+dt(r))),r*q]
    qstart=q0+np.hypot(1.,q0)*q0*r0**2/(4*(1+dt(0.)))
    s=solve_ivp(rhs,(r0,1.),[qstart,q0*r0*r0/2],rtol=rtol,atol=rtol/100,max_step=max_step,dense_output=True)
    if not s.success:
        raise RuntimeError(s.message)
    return lambda r: s.sol(np.maximum(r,r0))[0]


def fixed_wall(dt=lambda r: 0., qw=QW, **kwargs):
    q0=brentq(lambda q: solution(q,dt,**kwargs)(1.)-qw,0.01,3.8,xtol=1e-11) if dt(0.)==0 else brentq(lambda q: solution(q,dt,**kwargs)(1.)-qw,0.01,8.,xtol=1e-11)
    return solution(q0,dt,**kwargs)


def friction_re(re=RE):
    return .5*re*np.sqrt(blasius(re)/8.)


def core_model(q, re=RE):
    """Eq. 6-7; sigma/sigma_intrinsic=sqrt(1+q²), conserved area charge."""
    rt=friction_re(re)
    beta=RELAXATION/re**.875
    def residual(r):
        eta=rt*(1-r)
        fluct=min(.9,.171*(np.arcsinh(.3911*eta-np.sinh(1.46))+1.46))
        return fluct-beta*np.hypot(1.,q(r))
    a=brentq(residual,0.,1.)
    qc=2*quad(lambda r:r*q(r),0.,a,epsabs=1e-10)[0]/a**2
    return a,qc,lambda r:np.where(np.asarray(r)<a,qc,q(r))


def eddy_closure(re=RE):
    """Provisional matching of ESA eq.12/14, using natural log and Blasius.
    Author-specific transition constants are not tabulated; infer a C1
    match to U+=eta on the upper root, then match the eddy diffusivity.
    """
    rt=friction_re(re)
    eta1=float(max(np.roots([1.,6-14.8,7.4**2-36])))
    b=np.log(eta1)-np.arctanh((eta1-7.4)/6)
    def outer(e):
        x=1-e/rt
        return .395*rt/(2*(1+2.06))*(1-x*x)*(1+2.06*x*x)
    def inner(e):
        return e/(6*(1-np.tanh(np.log(e)-b)**2))-1
    eta2=brentq(lambda e:inner(e)-outer(e),eta1,rt)
    # delta=R for R+=1, VR0=D0/delta using delta²=D0 eps/sigma.
    d0_over_nu=RELAXATION/re**.875*rt
    def dt(r):
        e=rt*(1-r)
        return (0. if e<=eta1 else inner(e) if e<eta2 else outer(e))/d0_over_nu
    return dt,dict(Re_tau=rt,D0_over_nu=d0_over_nu,eta1=eta1,eta2=eta2,b=b)
