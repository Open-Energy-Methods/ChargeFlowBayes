"""Finite-grid Bayes and discretized mutual information; no MCMC claim."""
import numpy as np
from scipy.special import logsumexp, ndtr, xlogy
from .physics import current
NOISE=100.0 # pA, synthetic fixed instrument noise
DESIGNS=np.array([(u,l) for u in [1.5,2.5,3.5,4.5,6.] for l in [.5,2.,5.,12.,30.]])
FIXED=[0,24,7,17,12]

def grid(n=51):
    a,b=np.meshgrid(np.linspace(-8.5,-6.5,n),np.linspace(-4.3,-2.3,n),indexing='ij')
    return np.column_stack((a.ravel(),b.ravel()))

def predictions(theta, exponent=.8):
    return np.array([current(u,l,10**theta[:,0],10**theta[:,1],exponent=exponent)*1e12 for u,l in DESIGNS])

def update(p, mu, y, noise=NOISE):
    with np.errstate(divide='ignore'):
        z=np.log(p)-.5*((mu-y)/noise)**2
    return np.exp(z-logsumexp(z))

def entropy(p,axis=-1): return -np.sum(xlogy(p,p),axis=axis)

def eig_tables(mu,noise=NOISE,bins_per_sigma=2):
    # Each candidate gets a separate observation partition, including both tails.
    tables=[]
    for m in mu:
        edges=np.r_[-np.inf,np.arange(m.min()-7*noise,m.max()+7*noise+noise/bins_per_sigma,noise/bins_per_sigma),np.inf]
        if len(edges)>25000: raise ValueError('excessive observation bins')
        t=np.diff(ndtr((edges[:,None]-m[None,:])/noise),axis=0)
        tables.append((t,entropy(t,axis=0)))
    return tables

def eig(p,tables):
    return np.array([entropy(t@p)-h@p for t,h in tables])

def run_trial(theta,mu,tables,seed,strategy,truth=None,steps=5):
    rng=np.random.default_rng(seed)
    idx=rng.integers(len(theta)); truth=mu[:,idx] if truth is None else truth[:,idx]
    noise=rng.normal(0,NOISE,size=len(DESIGNS)) # paired noise for candidate across strategies
    p=np.full(len(theta),1/len(theta)); chosen=[]; history=[]
    random_order=rng.permutation(len(DESIGNS))
    for i in range(steps):
        if strategy=='eig':
            v=eig(p,tables); v[chosen]=-np.inf; j=int(np.argmax(v))
        elif strategy=='fixed': j=FIXED[i]
        elif strategy=='random': j=int(random_order[i])
        else: raise ValueError(strategy)
        p=update(p,mu[j],truth[j]+noise[j]); chosen.append(j); history.append(float(entropy(p)))
    mean=p@theta
    # Discrete randomized posterior PIT, appropriate for ties on the grid.
    pit=[float(p[theta[:,k]<theta[idx,k]].sum()+rng.random()*p[theta[:,k]==theta[idx,k]].sum()) for k in range(2)]
    return dict(seed=seed,strategy=strategy,chosen=chosen,entropy=history,rmse=float(np.sqrt(np.mean((mean-theta[idx])**2))),pit=pit,truth=theta[idx].tolist(),posterior_mean=mean.tolist())
