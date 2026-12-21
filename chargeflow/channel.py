"""2D periodic streamwise, wall-bounded transverse scalar transport.

Uniform Cartesian finite volumes; supplied face velocities must be discretely
solenoidal and impermeable at walls. First-order upwind advection, centered
diffusion, explicit Euler with positivity bound. SI units. One-way coupling.
"""
import numpy as np


class Channel:
    def __init__(self,nx,ny,length,height,D,tau,wall=(1.,1.)):
        if nx<3 or ny<3 or min(length,height,D,tau)<=0:
            raise ValueError("invalid channel")
        self.nx,self.ny=nx,ny
        self.dx,self.dy=length/nx,height/ny
        self.D,self.tau=D,tau
        self.wall=np.asarray(wall,float)
        if self.wall.shape!=(2,) or not np.isfinite(self.wall).all():
            raise ValueError("invalid wall values")

    def validate_velocity(self,u,v):
        u,v=np.asarray(u,float),np.asarray(v,float)
        if u.shape!=(self.nx,self.ny) or v.shape!=(self.nx,self.ny+1):
            raise ValueError("invalid face velocity shape")
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("nonfinite velocity")
        if np.max(abs(v[:,[0,-1]]))>1e-12:
            raise ValueError("wall penetration")
        div=(u-np.roll(u,1,axis=0))/self.dx+np.diff(v,axis=1)/self.dy
        scale=max(np.max(abs(u))/self.dx,np.max(abs(v))/self.dy,1.)
        if np.max(abs(div))>1e-10*scale:
            raise ValueError("velocity not discretely solenoidal")
        return u,v

    def fluxes(self,c,u,v):
        c=np.asarray(c,float)
        if c.shape!=(self.nx,self.ny) or not np.isfinite(c).all():
            raise ValueError("invalid scalar field")
        u,v=self.validate_velocity(u,v)
        right=np.roll(c,-1,axis=0)
        fx=u*np.where(u>=0,c,right)-self.D*(right-c)/self.dx
        fy=np.zeros_like(v)
        fy[:,1:-1]=v[:,1:-1]*np.where(v[:,1:-1]>=0,c[:,:-1],c[:,1:])-self.D*np.diff(c,axis=1)/self.dy
        fy[:,0]=2*self.D*(self.wall[0]-c[:,0])/self.dy
        fy[:,-1]=2*self.D*(c[:,-1]-self.wall[1])/self.dy
        return fx,fy

    def rhs(self,c,u,v):
        fx,fy=self.fluxes(c,u,v)
        return -(fx-np.roll(fx,1,axis=0))/self.dx-np.diff(fy,axis=1)/self.dy-c/self.tau

    def stable_dt(self,u,v):
        u,v=self.validate_velocity(u,v)
        rate=2*np.max(abs(u))/self.dx+2*np.max(abs(v))/self.dy+2*self.D/self.dx**2+3*self.D/self.dy**2+1/self.tau
        return .9/rate

    def step(self,c,u,v,dt):
        if not np.isfinite(dt) or dt<=0 or dt>self.stable_dt(u,v):
            raise ValueError("time step violates positivity bound")
        return c+dt*self.rhs(c,u,v)

    def balance(self,c,u,v):
        _,fy=self.fluxes(c,u,v)
        wall_input=self.dx*np.sum(fy[:,0]-fy[:,-1])
        relaxation=self.dx*self.dy*np.sum(c)/self.tau
        derivative=self.dx*self.dy*np.sum(self.rhs(c,u,v))
        return dict(wall_input=float(wall_input),relaxation=float(relaxation),
                    derivative=float(derivative),residual=float(derivative-wall_input+relaxation))

    def current(self,c,u):
        """Streamwise current per unit span at each right face (A/m)."""
        return self.dy*np.sum(u*.5*(c+np.roll(c,-1,axis=0)),axis=1)


def streamfunction_faces(psi,dx,dy):
    """Vertex streamfunction (nx,ny+1), periodic x, constant on each wall.
    u at right cell face; v at lower/upper face. Discrete curl cancels exactly.
    """
    psi=np.asarray(psi,float)
    u=np.diff(psi,axis=1)/dy
    v=-(psi-np.roll(psi,1,axis=0))/dx
    return u,v
