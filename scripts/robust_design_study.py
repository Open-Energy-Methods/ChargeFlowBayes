"""Paired synthetic model-aware design study; no physical validation claims."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.bayes import Problem,FIXED
from chargeflow.model_average import ModelAverage
from chargeflow.binned_design import BinnedDesign,conditional_bins,entropy
NAMES=['nominal','cubic_wall','sct_0p7']
def problems(nr,nd):
    out=[]
    for name in NAMES:
        z=np.load(ROOT/'results/v02'/f'forward_{name}.npz');out.append(Problem(z['log_D'],z['logG'],n_rho=nr,n_D=nd))
    return out

def sample(models,n,seed,kind):
    rng=np.random.default_rng(seed);theta=models[0].sample_prior(rng,n)
    k=rng.integers(0,2,n) if kind=='mix' else np.full(n,kind)
    pred=np.stack([m.predict(theta) for m in models])[k,np.arange(n)]
    return theta,pred+models[0].noise_sd(pred)*rng.standard_normal(pred.shape)

def update(p,a,j,y):
    lp=np.log(np.maximum(p,1e-300))-.5*((y[:,None]-a.mu[j])/a.sd[j])**2-np.log(a.sd[j]);return np.exp(lp-logsumexp(lp,axis=1,keepdims=True))

def train(a,b,models,seed,n=96):
    _,y=sample(models,n,seed,'mix');p=np.full((n,a.N*a.K),1/(a.N*a.K));chosen=[];trace=[]
    for _ in range(5):
        s=b.scores(p).mean(axis=0);s[chosen]=-np.inf;j=int(s.argmax());trace.append([j,float(s[j]),float(np.sort(s)[-2])]);chosen.append(j);p=update(p,a,j,y[:,j])
    return chosen,trace

def summarize(rows):
    return dict(rmse=np.sqrt(np.mean(np.array([r['err'] for r in rows])**2,axis=0)).tolist(),coverage90=np.mean([r['covered90'] for r in rows],axis=0).tolist(),mean_sd=np.mean([r['sd'] for r in rows],axis=0).tolist(),entropy=float(np.mean([r['entropy'] for r in rows])),mean_model_mass=None if rows[0]['model_mass'] is None else np.mean([r['model_mass'] for r in rows],axis=0).tolist())

def convergence():
    _,y=sample(problems(121,81),4,91423,'mix');hist=[[],[(4,y[0,4])],[(4,y[1,4]),(24,y[1,24])],[(4,y[2,4]),(24,y[2,24]),(9,y[2,9]),(19,y[2,19])]];out={}
    for nr,nd,nb in [(81,61,320),(121,81,320),(121,81,640),(161,121,640)]:
        m=problems(nr,nd);a=ModelAverage(m[:2]);p=np.stack([a.posterior(o) for o in hist]);scores=[]
        for mu,sd in zip(a.mu,a.sd):
            c=conditional_bins(mu,sd,m[0].sigma_abs,nb);scores.append(entropy(p@c.T,axis=1)-p@entropy(c,axis=0))
        scores=np.array(scores).T
        for i,o in enumerate(hist):
            for j,_ in o:scores[i,j]=-1.
        out[f'{nr}x{nd}_{nb}']=dict(scores=scores.tolist(),selected=scores.argmax(axis=1).tolist(),mean=[(a.marginal(q)@m[0].theta).tolist() for q in p],model_mass=[a.model_mass(q).tolist() for q in p])
    return out

def run(n=60,nr=121,nd=81,bins=320):
    models=problems(nr,nd);a=ModelAverage(models[:2]);b=BinnedDesign(a,bins);nom=models[0];fixed,trace=train(a,b,models,81000);print('fixed',fixed,flush=True);alt,atrace=train(a,b,models,81001);print('alt',alt,flush=True);rows=[]
    for k,name in enumerate(NAMES):
        truth,y=sample(models,n,220000+k,k);p=np.full((n,a.N*a.K),1/(a.N*a.K));chosen=np.full((n,5),-1,dtype=int)
        for i in range(5):
            s=b.scores(p);s[np.arange(n)[:,None],chosen[:,:i]]=-np.inf;j=s.argmax(axis=1);chosen[:,i]=j
            for jj in np.unique(j):
                mask=j==jj;p[mask]=update(p[mask],a,jj,y[mask,jj])
        seqs={'joint_adaptive':chosen,'bma_optimized_fixed':np.tile(fixed,(n,1)),'bma_legacy_fixed':np.tile(FIXED,(n,1)),'bma_random':np.stack([np.random.default_rng(430000+i).choice(25,5,replace=False) for i in range(n)]),'nominal_same_adaptive':chosen}
        for st,seq in seqs.items():
            for i,js in enumerate(seq):
                obs=[(int(j),float(y[i,j])) for j in js];p0=a.posterior(obs);q=nom.posterior(obs) if st.startswith('nominal') else a.marginal(p0)
                rows.append(dict(scenario=name,seed=i,strategy=st,chosen=js.tolist(),truth=truth[i].tolist(),observations=[v for j,v in obs],model_mass=None if st.startswith('nominal') else a.model_mass(p0).tolist(),entropy=nom.entropy_reduction(q),**nom.summaries(q,truth[i])))
        print('scenario',name,flush=True)
    summary={name:{st:summarize([r for r in rows if r['scenario']==name and r['strategy']==st]) for st in seqs} for name in NAMES};rng=np.random.default_rng(53778);pairs={}
    for name in NAMES:
        x={s:np.array([r['err'] for r in rows if r['scenario']==name and r['strategy']==s])**2 for s in seqs};pairs[name]={}
        for st in seqs:
            if st=='joint_adaptive':continue
            d=x['joint_adaptive']-x[st];boot=d[rng.integers(0,n,(4000,n))].mean(axis=1);pairs[name][st]=dict(mean=d.mean(axis=0).tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).tolist())
    return dict(status='synthetic paired study; joint parameter/model quantized EIG; no physical validation',n_per_scenario=n,grid=[nr,nd],bins=bins,fixed=fixed,training_trace=trace,alternative_fixed=alt,alternative_training_trace=atrace,summary=summary,paired_mse_differences=pairs,rows=rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=60);ap.add_argument('--convergence-only',action='store_true');args=ap.parse_args();out=ROOT/'results'/'robust_design';out.mkdir(exist_ok=True)
    if args.convergence_only:
        r=convergence();(out/'convergence.json').write_text(json.dumps(r,indent=2)+'\n');print({k:v['selected'] for k,v in r.items()})
    else:
        r=run(n=args.n);(out/'study.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['summary'],indent=2))
