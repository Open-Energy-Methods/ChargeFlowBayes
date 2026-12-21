"""Laminar channel streaming-current identifiability, not turbulent validation.
Uniform log priors, grid posterior, independent analytical continuum truth.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import eigh_tridiagonal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from chargeflow.channel import Channel
from flowassimilate.channel_flow import ChannelFlow

FLOW_REF="7948fdd313ec831bd7cb0cc1e11b0334c590a6"
H=.02
NU=2.2e-5
TAU=100.
TIMES=np.array([.5,2.,10.,40.])
BOUNDS=np.array([[-1.,0.],[-8.,-6.],[-6.,-4.]])
NAMES=["log10_mean_velocity","log10_diffusivity","log10_wall_charge"]
SENSORS=np.array([.15,.5,.85])
ARMS=("velocity","electrical","joint")


def profile(n,D):
    # Exact time integration of transverse FV semi-discretization.
    dy=H/n;a=D/dy**2
    diag=np.full(n,-2*a-1/TAU);diag[[0,-1]]=-3*a-1/TAU
    lam,V=eigh_tridiagonal(diag,np.full(n-1,a))
    b=np.zeros(n);b[[0,-1]]=2*a
    return ((np.expm1(TIMES[:,None]*lam)/lam)*(V.T@b))@V.T


def bank(n,ds):
    f=ChannelFlow(4,n,.1,H,NU,12*NU/H**2)
    u=f.steady()
    uf,vf=f.faces(u)
    currents=[]
    for D in ds:
        ch=Channel(4,n,.1,H,D,TAU)
        ch.validate_velocity(uf,vf)
        c=profile(n,D)
        # Verify the independently evolved transverse operator against public FV RHS.
        probe=c[-1]
        rhs=ch.rhs(np.tile(probe,(4,1)),uf,vf)[0]
        expected=D*np.diff(np.r_[2*(probe[0]-1),np.diff(probe),2*(1-probe[-1])])/ch.dy**2-probe/TAU
        # Boundary flux at bottom is 2*(probe[0]-1); expected uses gradient difference.
        np.testing.assert_allclose(rhs,expected,rtol=1e-8,atol=1e-9)
        currents.append([ch.current(np.tile(q,(4,1)),uf).mean() for q in c])
    return np.array(currents),6*SENSORS*(1-SENSORS)


def continuum(D):
    # Fourier sine expansion for zero initial scalar and unit wall charge.
    # Integral of Poiseuille velocity times each sine mode is analytical.
    k=np.arange(1,2000,2)*np.pi
    decay=D*(k/H)**2+1/TAU
    coeff=4*D*k/H**2/decay
    return H*((-np.expm1(-TIMES[:,None]*decay))*coeff*(24/k**3)).sum(axis=1)


def run(n,ng,cases,seed):
    grid=[np.linspace(*b,ng) for b in BOUNDS]
    A,D,W=np.meshgrid(*grid,indexing="ij")
    theta=np.stack((A,D,W),axis=-1).reshape(-1,3)
    currents,vel=bank(n,10**grid[1])
    pred_i=(10**(A+W))[...,None]*currents[None,:,None,:]
    pred_u=10**A[...,None]*vel
    rng=np.random.default_rng(seed)
    rows=[]
    for case in range(cases):
        truth=rng.uniform(BOUNDS[:,0],BOUNDS[:,1])
        a,d,w=10**truth
        i=a*w*continuum(d);u=a*vel
        # Known synthetic instrument scales, fixed across arms.
        si=np.hypot(1e-12,.05*i);su=np.full(3,.01)
        yi=i+si*rng.normal(size=4);yu=u+su*rng.normal(size=3)
        pred_sigma=np.hypot(1e-12,.05*pred_i)
        li=np.sum(-.5*((pred_i-yi)/pred_sigma)**2-np.log(pred_sigma),axis=-1)
        lu=-.5*np.sum(((pred_u-yu)/su)**2,axis=-1)
        # Trapezoidal quadrature of continuous uniform log prior.
        weights=np.ones(ng);weights[[0,-1]]=.5
        lp=np.log(weights[:,None,None]*weights[None,:,None]*weights[None,None,:])
        for arm,ll in zip(ARMS,(lu,li,lu+li)):
            logp=(ll+lp).ravel();p=np.exp(logp-logsumexp(logp))
            mean=p@theta
            delta=theta-mean
            cov=(delta.T*p)@delta
            bounds=[]
            for j,g in enumerate(grid):
                axes=tuple(k for k in range(3) if k!=j)
                marginal=p.reshape((ng,)*3).sum(axis=axes)
                cdf=np.cumsum(marginal)-.5*marginal
                bounds.append(np.interp([.05,.95],np.r_[0.,cdf,1.],np.r_[g[0],g,g[-1]]).tolist())
            rows.append(dict(case=case,arm=arm,truth=truth.tolist(),mean=mean.tolist(),covariance=cov.tolist(),bounds90=bounds,observed_current=yi.tolist(),observed_velocity=yu.tolist(),current_sigma=si.tolist(),velocity_sigma=su.tolist()))
    summary={}
    for arm in ARMS:
        rr=[r for r in rows if r["arm"]==arm]
        err=np.array([r["mean"] for r in rr])-np.array([r["truth"] for r in rr])
        b=np.array([r["bounds90"] for r in rr]);t=np.array([r["truth"] for r in rr])
        summary[arm]=dict(rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),coverage90=np.mean((t>=b[:,:,0])&(t<=b[:,:,1]),axis=0).tolist(),mean_width90=np.mean(b[:,:,1]-b[:,:,0],axis=0).tolist())
    return dict(flow_ref=FLOW_REF,n=n,grid=ng,cases=cases,seed=seed,parameters=NAMES,prior_bounds=BOUNDS.tolist(),times=TIMES.tolist(),rows=rows,summary=summary,scope="synthetic unidirectional laminar channel; no turbulent validation; truth continuum series; numerical FV inverse")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,default=128);p.add_argument("--grid",type=int,default=41)
    p.add_argument("--cases",type=int,default=48);p.add_argument("--seed",type=int,default=20261221)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=run(a.n,a.grid,a.cases,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["summary"]))
