"""Whole-case cross-validation of a physics-constrained Gaussian process.

No hyperparameter selection on held-out outcomes. Fixed priors and two
predeclared sensitivity variants. Per-case scores, not IID radial samples.
"""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.integrate import cumulative_trapezoid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.dns_profiles import reconstruct,CLOSURES
from chargeflow.probabilistic_closure import ClosureGP,coordinates
from chargeflow.scalar_closure import scalar_eddy_plus,dUdy_plus

OUT=ROOT/'results/probabilistic_closure'
Z90=float(ndtri(.95))
PRIORS={'baseline':{},'narrow':{'amplitude':.25,'case_amp':.05},
        'wide':{'amplitude':.65,'case_amp':.20}}


def load():
    cases={}
    for r in csv.DictReader((ROOT/'data/dns/profile_manifest.csv').open()):
        name=r['case'];rp,pr=float(r['Re_tau']),float(r['Pr'])
        path=ROOT/'data/dns/profiles'/(name+'.dat')
        p=reconstruct(np.loadtxt(path),rp,pr,r['forcing'])
        mask=p['gradient_resolved']&(p['apparent']>0)&(p['gradient']>0)&(p['flux']>0)&(p['y_face']>=.2)&(p['y_face']<=.9*rp)
        y=p['y_face'][mask]; a=p['apparent'][mask]
        # Uniform log-wall-distance sampling: equal number per case.
        # Avoid interpolation across masked gaps: take nearest actual row.
        anchors=np.geomspace(y[0],y[-1],40)
        ix=np.unique(np.abs(np.log(y[:,None]/anchors)).argmin(axis=0))
        yy=y[ix];target=np.log10(a[ix]/scalar_eddy_plus(yy,rp,'scalar_cubic'))
        cases[name]=dict(rp=rp,pr=pr,forcing=r['forcing'],Nu=float(r['Nu']),
                         p=p,x=coordinates(yy,rp,pr,r['forcing']),target=target,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return cases


def train(cases,names,prior):
    x=np.concatenate([cases[n]['x'] for n in names])
    y=np.concatenate([cases[n]['target'] for n in names])
    ids=np.concatenate([np.repeat(n,len(cases[n]['target'])) for n in names])
    return ClosureGP(**PRIORS[prior]).fit(x,y,ids)


def scores(truth,mu,sd):
    e=mu-truth
    return dict(rmse=float(np.sqrt(np.mean(e*e))),coverage90=float(np.mean(abs(e)<=Z90*sd)),
                mean_width90=float(2*Z90*np.mean(sd)),
                logscore=float(np.mean(-.5*(e/sd)**2-np.log(sd)-.5*np.log(2*np.pi))))


def nusselt(model,c):
    # Median closure; existing velocity/energy integral, not DNS velocity.
    rp,pr,f=c['rp'],c['pr'],c['forcing']; y=rp*np.linspace(0,1,4097)**3
    r=1-y/rp;u=cumulative_trapezoid(dUdy_plus(y,rp),y,initial=0);w=u*r
    if f=='UIH': flux=r
    else:
        integ=-cumulative_trapezoid(w[::-1],y[::-1],initial=0)[::-1]
        flux=np.divide(integ,r*integ[0],out=np.zeros_like(r),where=r>0)
    d,_=model.diffusivity(y,rp,pr,f,allow_extrapolation=True)
    t=cumulative_trapezoid(flux/(1/pr+d),y,initial=0)
    return float(2*rp*pr*np.trapezoid(w,y)/np.trapezoid(w*t,y))


def assess(model,name,c,fold,prior):
    p=c['p'];y=p['y_face'];rp,pr,f=c['rp'],c['pr'],c['forcing']
    mask=p['gradient_resolved']&(p['apparent']>0)&(p['gradient']>0)&(p['flux']>0)&(y>=.2)&(y<=.9*rp)
    y=y[mask];truth=np.log10(p['apparent'][mask]);mu,sd=model.predict(coordinates(y,rp,pr,f))
    pred=mu+np.log10(scalar_eddy_plus(y,rp,'scalar_cubic'))
    regions={'radial':y>=1,'near_wall':y<=2,'log_weighted':np.ones(len(y),bool)}
    row=dict(case=name,fold=fold,prior=prior,forcing=f,Pr=pr,Re_tau=rp,
             inside_same_forcing_bounds=model.domain(rp,pr,f),regions={})
    baselines={k:np.log10(scalar_eddy_plus(y,rp,k)) for k in CLOSURES}
    for reg,m in regions.items():
        if reg=='log_weighted':
            # Score equal log-distance quadrature points by nearest DNS row.
            ix=np.unique(np.abs(np.log(y[:,None]/np.geomspace(y[0],y[-1],40))).argmin(axis=0))
        else:ix=np.flatnonzero(m)
        if not len(ix):continue
        row['regions'][reg]=dict(n=len(ix),gp=scores(truth[ix],pred[ix],sd[ix]),
            baselines={k:float(np.sqrt(np.mean((v[ix]-truth[ix])**2))) for k,v in baselines.items()})
    nu=nusselt(model,c);row['Nu_pred']=nu;row['Nu_error_pct']=100*(nu/c['Nu']-1)
    return row,dict(y=y.tolist(),truth=truth.tolist(),mean=pred.tolist(),sd=sd.tolist(),baselines={k:v.tolist() for k,v in baselines.items()})


def summarize(rows):
    out={}
    for reg in ('radial','near_wall','log_weighted'):
        rr=[r['regions'][reg] for r in rows if reg in r['regions']]
        out[reg]=dict(cases=len(rr),gp={k:float(np.mean([r['gp'][k] for r in rr])) for k in rr[0]['gp']},
                      baselines={k:float(np.mean([r['baselines'][k] for r in rr])) for k in CLOSURES})
    out['Nu_mean_abs_error_pct']=float(np.mean([abs(r['Nu_error_pct']) for r in rows]))
    return out


def run():
    cases=load(); names=list(cases); rows=[]; curves={}
    folds=[('LOCO:'+n,[n]) for n in names]
    # Stress tests isolate forcing family, and all Pr=1 (shared Pr across families).
    folds += [('block:UIH',[n for n in names if cases[n]['forcing']=='UIH']),
              ('block:CHF',[n for n in names if cases[n]['forcing']=='CHF']),
              ('block:Pr1',[n for n in names if cases[n]['pr']==1])]
    for prior in PRIORS:
        for fold,held in folds:
            if prior!='baseline' and not fold.startswith('LOCO:'):continue
            training=[n for n in names if n not in held]
            model=train(cases,training,prior)
            for name in held:
                row,curve=assess(model,name,cases[name],fold,prior)
                row['training_cases']=training;rows.append(row)
                if prior=='baseline' and fold.startswith('LOCO:'):curves[name]=curve
            print(prior,fold,flush=True)
    summary={}
    for prior in PRIORS:
        summary[prior]=summarize([r for r in rows if r['prior']==prior and r['fold'].startswith('LOCO:')])
    for fold,_ in folds[-3:]:summary[fold]=summarize([r for r in rows if r['fold']==fold])
    result=dict(scope='positive downgradient thermal DNS only; fixed GP priors; no oil validation',priors=PRIORS,
                case_count=len(cases),source_hashes={n:c['sha256'] for n,c in cases.items()},
                summary=summary,rows=rows)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'study.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (OUT/'heldout_curves.json').write_text(json.dumps(curves,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,n in zip(axes,['UIH1','CHF180']):
        c=curves[n];y=np.array(c['y']);m=np.array(c['mean']);sd=np.array(c['sd'])
        ax.loglog(y,10**np.array(c['truth']),'.',label='Held-out DNS',ms=3)
        ax.loglog(y,10**m,label='GP median')
        ax.fill_between(y,10**(m-Z90*sd),10**(m+Z90*sd),alpha=.2,label='90% pointwise interval')
        ax.loglog(y,10**np.array(c['baselines']['nominal']),'--',label='Nominal')
        ax.set(xlabel='Wall distance y+',ylabel='Turbulent diffusivity / nu',title=n+' (whole case held out)');ax.legend(fontsize=8)
    fig.savefig(OUT/'heldout_profiles.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    rr=[r for r in rows if r['prior']=='baseline' and r['fold'].startswith('LOCO:')]
    ax.bar(np.arange(len(rr)),[r['regions']['radial']['gp']['coverage90'] for r in rr]);ax.axhline(.9,ls='--',color='k')
    ax.set(xticks=np.arange(len(rr)),xticklabels=[r['case'] for r in rr],ylabel='90% interval coverage (fraction of rows)',ylim=(0,1.05));ax.tick_params(axis='x',rotation=65)
    fig.savefig(OUT/'coverage.png',dpi=180);plt.close(fig)
    print('GP_SUMMARY '+json.dumps(summary),flush=True)
    return result

if __name__=='__main__':run()
