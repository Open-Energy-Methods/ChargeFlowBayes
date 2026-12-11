"""Sparse decision convergence and held-sequence posterior/prior sensitivity."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.discrepancy_study import HOLDOUT, NAMES
from scripts.robust_design_study import problems
from chargeflow.discrepancy import DiscrepancyAverage
from chargeflow.binned_design import conditional_bins,entropy

def score_one(a,p,j,bins):
    c=conditional_bins(a.mu[j],a.sd[j],a.models[0].sigma_abs,bins)
    pred=p@c.T;hp=entropy(pred,axis=1);joint=hp-p@entropy(c,axis=0);cut=a.N*a.K
    m=p[:,:cut].sum(axis=1);g=p[:,:cut]@c[:,:cut].T;h=p[:,cut:]@c[:,cut:].T
    info=np.maximum(hp-entropy(g,axis=1)-entropy(h,axis=1)+entropy(np.column_stack([m,1-m]).clip(0,1),axis=1),0.)
    return joint+2*info

def run():
    data=json.loads((ROOT/'results/discrepancy/study.json').read_text());rows=data['rows'];hist=[[]]
    for i,name in enumerate(NAMES):
        r=next(r for r in rows if r['scenario']==name and r['strategy']=='discrepancy_diagnostic' and r['seed']==i)
        hist.append(list(zip(r['chosen'][:i%4+1],r['observations'][:i%4+1])))
    scores={}
    for nr,nd,bins in [(81,61,160),(81,61,320),(121,81,320)]:
        a=DiscrepancyAverage(problems(nr,nd)[:2]);p=np.stack([a.posterior(o) for o in hist]);s=np.stack([score_one(a,p,j,bins) for j in range(25)],axis=1)
        s[:,HOLDOUT]=-np.inf
        for i,o in enumerate(hist):
            for j,y in o:s[i,j]=-np.inf
        # margins between best and second best design
        scores[f'{nr}x{nd}_{bins}']={'selected':s.argmax(axis=1).tolist(),'margin':(np.sort(s,axis=1)[:,-1]-np.sort(s,axis=1)[:,-2]).tolist()};print(scores,flush=True)
    sample=[r for r in rows if r['strategy']=='discrepancy_diagnostic' and r['seed']<20];sens={}
    for nr,nd,w,label in [(81,61,(.6,.3,.1),'base'),(121,81,(.6,.3,.1),'fine'),(81,61,(.85,.10,.05),'skeptical'),(81,61,(.3,.4,.3),'permissive')]:
        m=problems(nr,nd);a=DiscrepancyAverage(m[:2],weights=w);out=[]
        for r in sample:
            p=a.posterior(zip(r['chosen'],r['observations']));q=a.marginal(p)[0];ss=m[0].summaries(q,np.array(r['truth']));h=float(a.cdf(p,HOLDOUT,r['holdout_y'])[0]);lp=float(a.predictive_logpdf(p,HOLDOUT,r['holdout_y'])[0])+np.log(1e-12);out.append(dict(scenario=r['scenario'],seed=r['seed'],mean=ss['mean'],sd=ss['sd'],err=ss['err'],covered90=ss['covered90'],holdout_pit=h,logscore=lp,positive_scale=float(1-a.scale_mass(p)[0,0])))
        sens[label]={'weights':w,'grid':[nr,nd],'rows':out,'summary':{name:{'rmse':np.sqrt(np.mean(np.array([r['err'] for r in out if r['scenario']==name])**2,axis=0)).tolist(),'coverage90':np.mean([r['covered90'] for r in out if r['scenario']==name],axis=0).tolist(),'positive_scale':np.mean([r['positive_scale'] for r in out if r['scenario']==name]),'logscore':np.mean([r['logscore'] for r in out if r['scenario']==name])} for name in NAMES}}
    mean=np.max(np.abs(np.array([r['mean'] for r in sens['base']['rows']])-np.array([r['mean'] for r in sens['fine']['rows']])))
    return dict(decision_histories=hist,decision_convergence=scores,posterior_replay_count=len(sample),max_mean_change=float(mean),sensitivity=sens)
if __name__=='__main__':
    r=run();(ROOT/'results/discrepancy/audit.json').write_text(json.dumps(r,indent=2)+'\n')
