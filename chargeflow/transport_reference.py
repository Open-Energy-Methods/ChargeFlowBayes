"""Independent P1 Galerkin radial transport in SI units.

Weak form: M_U dc/dx + (K_D + M/tau)c = boundary forcing.
No production finite-volume matrix or axial marching is used.
"""
import numpy as np
from scipy.sparse import coo_matrix, bmat, csr_matrix, diags
from scipy.sparse.linalg import expm_multiply
from scipy.special import i0e
from numpy.polynomial.legendre import leggauss


def steady_analytic(r,R,D,tau):
    z=np.asarray(r)/np.sqrt(D*tau)
    Z=R/np.sqrt(D*tau)
    return i0e(z)/i0e(Z)*np.exp(z-Z)


class RadialReference:
    def __init__(self,r,velocity,diffusivity,tau):
        self.r=np.asarray(r,float)
        if self.r.ndim!=1 or len(r)<3 or self.r[0]!=0 or np.any(np.diff(self.r)<=0) or tau<=0:
            raise ValueError("invalid radial grid or relaxation time")
        self.tau=tau
        a=self.r[:-1]; h=np.diff(self.r)
        z,w=leggauss(5)
        phi=np.stack(((1-z)/2,(1+z)/2),axis=1)
        x=a[:,None]+h[:,None]*phi[:,1]
        weight=h[:,None]*w/2*x
        u=np.asarray(velocity(x))+np.zeros_like(x)
        d=np.asarray(diffusivity(x))+np.zeros_like(x)
        if np.any(u<=0) or np.any(d<=0) or not np.isfinite(u+d).all():
            raise ValueError("invalid coefficient at quadrature nodes")
        def assemble(local):
            i=np.arange(len(h))[:,None,None]+np.array([0,1])[None,:,None]
            j=np.arange(len(h))[:,None,None]+np.array([0,1])[None,None,:]
            return coo_matrix((local.ravel(),(np.broadcast_to(i,local.shape).ravel(),
                  np.broadcast_to(j,local.shape).ravel())),shape=(len(r),len(r))).tocsr()
        self.M=assemble(np.einsum("eq,qi,qj->eij",weight,phi,phi))
        self.A=assemble(np.einsum("eq,qi,qj->eij",weight*u,phi,phi))
        grad=np.array([-1.,1.])
        self.K=assemble(np.sum(weight*d,axis=1)[:,None,None]/h[:,None,None]**2*
                        grad[None,:,None]*grad[None,None,:])+self.M/tau
        # Row-summed advective mass: independent mass-lumped P1 formulation.
        mass=np.asarray(self.A.sum(axis=1)).ravel()[:-1]
        self.mass=mass
        self.L=-diags(1/mass)@self.K[:-1,:-1]
        self.b=-self.K[:-1,-1].toarray().ravel()/mass

    def steady(self):
        from scipy.sparse.linalg import spsolve
        return np.r_[spsolve(self.L,-self.b),1.]

    def march(self,lengths,method='BDF'):
        """Stiff sparse BDF with analytic Jacobian; independent axial integrator."""
        from scipy.integrate import solve_ivp
        lengths=np.asarray(lengths,float)
        if lengths.ndim!=1 or len(lengths)==0 or lengths[0]<=0 or np.any(np.diff(lengths)<=0):
            raise ValueError("strictly increasing positive lengths required")
        if method=="spectral":
            # Symmetric generalized eigenproblem K v = lambda M v.
            # Tridiagonal spectral reference; avoid stiff affine time stepping
            # and cancellation in L*c+b near the wall.
            from scipy.linalg import eigh_tridiagonal
            root=np.sqrt(self.mass)
            K=self.K[:-1,:-1]
            diagonal=K.diagonal()/self.mass
            off=K.diagonal(1)/(root[:-1]*root[1:])
            lam,V=eigh_tridiagonal(diagonal,off,lapack_driver="stebz")
            if lam[0]<=0:
                raise RuntimeError("nonpositive generalized eigenvalue; spectral reference not qualified")
            steady=self.steady()[:-1]
            a=V.T@(root*steady)
            profiles=((-np.expm1(-lengths[:,None]*lam))*a)@V.T/root
            return np.column_stack((profiles,np.ones(len(lengths))))
        sol=solve_ivp(lambda x,y:self.L@y+self.b,(0,lengths[-1]),
                      np.zeros(len(self.b)),t_eval=lengths,method=method,
                      jac=self.L,rtol=1e-9,atol=1e-11)
        if not sol.success: raise RuntimeError(sol.message)
        return np.column_stack((sol.y.T,np.ones(len(lengths))))

    def current(self,c):
        return float(2*np.pi*np.sum(self.A@c))

    def balance(self,c):
        """Integrated semidiscrete steady residual, including Dirichlet reaction."""
        residual=self.K@c
        return dict(wall_input=float(residual[-1]),relaxation=float(np.sum(self.M@c)/self.tau),
                    interior_residual=float(np.linalg.norm(residual[:-1],ord=np.inf)))
