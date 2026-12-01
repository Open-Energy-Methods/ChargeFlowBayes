"""Two independent models: lumped axial surrogate and resting diffuse layer.
Neither constitutes a reproduced turbulent Abedian–Sonin model.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0e
EPS0=8.8541878128e-12
NU=2.2e-5
EPS=2.2*EPS0
SIGMA=1.22e-13
R=0.04
U0=3.0
TAU=EPS/SIGMA

def current(U,L,qw,k0,exponent=0.8,tau=TAU,radius=R, qin=0.):
    """A; U m/s, L m, qw C/m³, k0 m/s. Plug-flow closure.
    Wall exchange j=k(qw-q), bulk sink q/tau. Not a published closure.
    """
    U,L,qw,k0=map(np.asarray,(U,L,qw,k0))
    if np.any(U<=0) or np.any(L<0) or np.any(k0<0) or tau<=0 or radius<=0:
        raise ValueError('invalid physical inputs')
    a=2*k0*(U/U0)**exponent/radius
    b=a+1/tau
    return np.pi*radius**2*U*(qin*np.exp(-b*L/U)+a*qw/b*(-np.expm1(-b*L/U)))

def resting_layer(qcentre=3.5, radius=1., weak=False, rtol=1e-10):
    """Dimensionless resting diffuse layer, provisional reading of Cabaleiro eq. 2.
    F=-r psi', F'=r q; q'=sqrt(1+q²) F/r. Weak limit uses factor 1.
    """
    r0=radius*1e-7
    factor=1. if weak else np.hypot(1.,qcentre)
    q0=qcentre+factor*qcentre*r0*r0/4
    def rhs(r,y):
        q,F=y
        return [(1. if weak else np.hypot(1.,q))*F/r,r*q]
    sol=solve_ivp(rhs,(r0,radius),[q0,qcentre*r0*r0/2],rtol=rtol,atol=rtol/100,dense_output=True)
    if not sol.success: raise RuntimeError(sol.message)
    return sol

def weak_exact(r,R,qwall):
    r=np.asarray(r)
    return qwall*np.exp(r-R)*i0e(r)/i0e(R)
