"""Paired synthetic stress test; new seeds, common reserved prediction site."""
import argparse,json,sys
from pathlib import Path
import numpy as np

from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.bayes import DESIGNS
from chargeflow.discrepancy import DiscrepancyAverage,DiagnosticDesign
from scripts.robust_design_study import problems

HOLDOUT=18
NAMES=['nominal','cubic_wall','sct_0p7','structured_bias','extra_scatter']

def sample(models,n,seed,kind):
    rng=np.random.default_rng(seed);theta=models[0].sample_prior(rng,n)
    mu=models[min(kind,2) if kind<3 else 0].predict(theta)
    sd=models[0].noise_sd(mu)
    if kind==3:
        # arbitrary smooth coherent error, no fitting to the previous study
        u,l=DESIGNS.T;mu=mu*(1+.20*(u-3.5)/2.5+.15*np.log(l/5)/np.log(6))
        sd=models[0].noise_sd(mu)
    if kind==4: sd=np.hypot(sd,.20*mu)
    return theta,mu+sd*rng.standard_normal(mu.shape)

def policy(a,designer,y,weight=0.,fixed=None):
    n=len(y);p=np.tile(a.prior,(n,1));seq=np.empty((n,5),int)
    for i in range(5):
        if fixed is None:
            scores,_=designer.scores(p,weight);scores[:,HOLDOUT]=-np.inf
            scores[np.arange(n)[:,None],seq[:,:i]]=-np.inf;j=scores.argmax(axis=1)
        else:j=np.full(n,fixed[i])
        seq[:,i]=j
        for jj in np.unique(j):
            m=j==jj;p[m]=a.update(p[m],jj,y[m,jj])
    return seq

def assess(a,base,theta,y,seq,scenario,strategy):
    rows=[];nom=a.models[0]
    for i,js in enumerate(seq):
        p=a.prior.copy();b=base.prior.copy();pits=[];bpits=[]
        for j in js:
            v=y[i,j];pits.append(float(a.cdf(p,j,v)[0]));bpits.append(float(base.cdf(b,j,v)[0]));p=a.update(p,j,v)[0];b=base.update(b,j,v)[0]
        q=a.marginal(p)[0];s=nom.summaries(q,theta[i]);
        for k in range(2):
            order=np.argsort(nom.theta[:,k]);cdf=np.cumsum(q[order]);vals=nom.theta[order,k];s.setdefault('width90',[]).append(float(vals[min(np.searchsorted(cdf,.95),len(vals)-1)]-vals[np.searchsorted(cdf,.05)]))
        h=float(a.cdf(p,HOLDOUT,y[i,HOLDOUT])[0]);logpdf=float(a.predictive_logpdf(p,HOLDOUT,y[i,HOLDOUT])[0]);
        # Predictive interval width, normalized to pA. Held-out log density in pA units.
        lo=float(np.min(a.mu[HOLDOUT]-12*a.sd[HOLDOUT]));hi=float(np.max(a.mu[HOLDOUT]+12*a.sd[HOLDOUT]));
        def quantile(prob): return brentq(lambda x: a.cdf(p,HOLDOUT,x)[0]-prob,lo,hi,xtol=1e-22)
        width=(quantile(.95)-quantile(.05))*1e12
        rows.append(dict(scenario=scenario,strategy=strategy,seed=i,truth=theta[i].tolist(),chosen=js.tolist(),observations=[float(y[i,j]) for j in js],holdout_y=float(y[i,HOLDOUT]),scale_mass=a.scale_mass(p)[0].tolist(),base_alarm=bool(np.min(2*np.minimum(bpits,1-np.array(bpits)))<.01),own_alarm=bool(np.min(2*np.minimum(pits,1-np.array(pits)))<.01),base_pits=bpits,own_pits=pits,holdout_pit=h,holdout_logscore_pA=logpdf+np.log(1e-12),holdout_width90_pA=width,**s))
    return rows

def summarize(rows):
    return dict(rmse=np.sqrt(np.mean(np.array([r['err'] for r in rows])**2,axis=0)).tolist(),coverage90=np.mean([r['covered90'] for r in rows],axis=0).tolist(),width90=np.mean([r['width90'] for r in rows],axis=0).tolist(),base_alarm=np.mean([r['base_alarm'] for r in rows]),own_alarm=np.mean([r['own_alarm'] for r in rows]),mean_positive_scale=np.mean([1-r['scale_mass'][0] for r in rows]),holdout_coverage90=np.mean([.05<=r['holdout_pit']<=.95 for r in rows]),holdout_logscore=np.mean([r['holdout_logscore_pA'] for r in rows]),holdout_width90_pA=np.mean([r['holdout_width90_pA'] for r in rows]))

def run(n,nr,nd,bins):
    models=problems(nr,nd);base=DiscrepancyAverage(models[:2],(0.,),(1.,));a=DiscrepancyAverage(models[:2]);b=DiagnosticDesign(base,bins);d=DiagnosticDesign(a,bins)
    old=json.loads((ROOT/'results/robust_design/study.json').read_text());fixed=old['fixed'];assert HOLDOUT not in fixed
    rows=[]
    for k,name in enumerate(NAMES):
        theta,y=sample(models,n,730000+k,k);j0=policy(base,b,y);j1=policy(a,d,y);j2=policy(a,d,y,weight=2.);jf=np.tile(fixed,(n,1))
        arms=[('bma_adaptive',base,j0),('bma_same_diagnostic',base,j2),('bma_fixed',base,jf),('discrepancy_same_bma',a,j0),('discrepancy_adaptive',a,j1),('discrepancy_diagnostic',a,j2),('discrepancy_fixed',a,jf)]
        for st,m,seq in arms:rows+=assess(m,base,theta,y,seq,name,st)
        print(name,flush=True)
    summary={name:{st:summarize([r for r in rows if r['scenario']==name and r['strategy']==st]) for st,_,_ in arms} for name in NAMES}
    rng=np.random.default_rng(451122);pairs={}
    for name in NAMES:
        pairs[name]={}
        for aa,bb in [('discrepancy_same_bma','bma_adaptive'),('discrepancy_diagnostic','bma_same_diagnostic'),('discrepancy_diagnostic','discrepancy_adaptive'),('discrepancy_diagnostic','discrepancy_fixed')]:
            ra=[r for r in rows if r['scenario']==name and r['strategy']==aa];rb=[r for r in rows if r['scenario']==name and r['strategy']==bb]
            d=np.column_stack([np.array([r['err'] for r in ra])**2-np.array([r['err'] for r in rb])**2,np.array([r['holdout_logscore_pA'] for r in ra])-np.array([r['holdout_logscore_pA'] for r in rb])]);boot=d[rng.integers(0,n,(4000,n))].mean(axis=1)
            pairs[name][aa+' minus '+bb]=dict(mean=d.mean(axis=0).tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).tolist())
    return dict(status='synthetic pilot, zero-mean independent discrepancy scale; no physical validation',n=n,grid=[nr,nd],bins=bins,holdout=HOLDOUT,fixed=fixed,scale_prior=[.60,.30,.10],scales=[0,.10,.25],diagnostic_weight=2.,summary=summary,paired_mse_and_logscore=pairs,rows=rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=60);ap.add_argument('--nr',type=int,default=81);ap.add_argument('--nd',type=int,default=61);ap.add_argument('--bins',type=int,default=160);ap.add_argument('--output',default='study.json');a=ap.parse_args();out=ROOT/'results/discrepancy';out.mkdir(exist_ok=True);r=run(a.n,a.nr,a.nd,a.bins);(out/a.output).write_text(json.dumps(r,indent=2)+'\n')
