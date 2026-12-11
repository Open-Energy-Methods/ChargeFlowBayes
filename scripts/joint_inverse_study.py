"""Joint inverse study with matched observations and excluded closure stress.

All results are conditional synthetic experiments, not oil calibration.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.interpolate import CubicSpline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.bayes import DESIGNS,LOG_RHO_W,log_d_bounds
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from chargeflow.high_schmidt import TransferredClosure,sample_reference
from chargeflow.transport import ChargeModel
from chargeflow.joint_inverse import JointInverse
from scripts.probabilistic_closure_study import load,train
from chargeflow.scalar_closure import scalar_eddy_plus

OUT=ROOT/'results/joint_inverse'
SEED=910220;N=60;NC=16
# Same strong fixed plan as previous studies, plus reserved prediction site.
SELECTED=[24,4,19,23,3];HOLDOUT=18;SITES=SELECTED+[HOLDOUT]
DS=DESIGNS[SITES]
SCENARIOS=('matched_bank','fresh_transfer','excluded_quartic')
ARMS=('nominal','fixed_transfer','shape_only','joint')

def forward(q,g,beta,d,nominal=False,n=240,steps=240):
    fluid=OIL.with_D(10**d)
    f=(lambda y,r:scalar_eddy_plus(y,r,'nominal')) if nominal else TransferredClosure(q,g,fluid.Sc,16,beta)
    out=np.empty(len(DS))
    for u in np.unique(DS[:,0]):
        ix=np.flatnonzero(DS[:,0]==u);ix=ix[np.argsort(DS[ix,1])]
        m=ChargeModel(fluid,.04,float(u),n=n,eddy_function=f)
        _,rho=m.march(DS[ix,1],steps=steps)
        out[ix]=[m.current(a) for a in rho]
    if not np.isfinite(out).all() or np.any(out<=0):raise RuntimeError('invalid forward current')
    return np.log(out)

def generate_tables(q,mu,draws,logD,beta):
    # Joint bank, plus shape-only conditional beta=-0.1 (central GH node).
    bank=np.empty((NC,len(beta),len(logD),len(DS)))
    for i,g in enumerate(draws):
        for j,b in enumerate(beta):
            bank[i,j]=[forward(q,g,b,d) for d in logD]
        print('table closure',i,flush=True)
    fixed=np.array([forward(q,mu,-.1,d) for d in logD])[None,:,:]
    nominal=np.array([forward(q,mu,0,d,True) for d in logD])[None,:,:]
    return bank,fixed,nominal

def make_models(logD,bank,fixed,nominal,beta,w,nr=121,nd=61,nc=NC):
    b=bank[:nc];center=int(np.argmin(abs(beta+.1)))
    return {'nominal':JointInverse(logD,nominal,[1],[0],nr,nd),
            'fixed_transfer':JointInverse(logD,fixed,[1],[-.1],nr,nd),
            'shape_only':JointInverse(logD,b[:,center],np.ones(nc),np.full(nc,-.1),nr,nd),
            'joint':JointInverse(logD,b.reshape(-1,len(logD),len(DS)),np.tile(w/nc,nc),np.tile(beta,nc),nr,nd)}

def assess(m,case,arm):
    truth=np.array(case['truth']);obs=list(enumerate(case['observations'][:5]))
    p=m.posterior(obs);s=m.summaries(p,truth)
    pit,logscore=m.predictive(p,5,case['observations'][5])
    return dict(scenario=case['scenario'],seed=case['seed'],arm=arm,truth=case['truth'],
                beta_truth=case['beta_truth'],holdout_pit=pit,holdout_logscore=logscore,
                beta_covered90=None if case['beta_truth'] is None or arm!='joint' else
                    bool(s['beta_bounds90'][0]<=case['beta_truth']<=s['beta_bounds90'][1]),**s)

def summarize(rows):
    return dict(rmse=np.sqrt(np.mean(np.array([r['err'] for r in rows])**2,axis=0)).tolist(),
        coverage90=np.mean([r['covered90'] for r in rows],axis=0).tolist(),
        width90=np.mean([r['width90'] for r in rows],axis=0).tolist(),
        mean_corr=float(np.mean([r['corr'] for r in rows])),
        holdout_coverage90=float(np.mean([.05<=r['holdout_pit']<=.95 for r in rows])),
        holdout_logscore=float(np.mean([r['holdout_logscore'] for r in rows])),
        beta_coverage90=None if rows[0]['beta_covered90'] is None else float(np.mean([r['beta_covered90'] for r in rows])),
        beta_rmse=None if rows[0]['beta_covered90'] is None else float(np.sqrt(np.mean([(r['beta_mean']-r['beta_truth'])**2 for r in rows]))),
        mean_beta_sd=float(np.mean([r['beta_sd'] for r in rows])),
        mean_closure_ess=float(np.mean([r['closure_ess'] for r in rows])),
        mean_physical_information=float(np.mean([r['physical_information'] for r in rows])))

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    # Archived prior draws are reused, independent fresh truth functions use a new seed.
    archive=json.loads((ROOT/'results/high_schmidt/study.json').read_text())
    q=np.array(archive['reference_q']);mu=np.array(archive['reference_mean'])
    draws=np.array(archive['reference_draws'][:NC])
    logD=np.linspace(*log_d_bounds(OIL),13)
    nodes,w=roots_hermitenorm(5);w=w/w.sum();beta=-.1+.1*nodes
    bank,fixed,nominal=generate_tables(q,mu,draws,logD,beta)
    np.savez_compressed(OUT/'forward.npz',q=q,mu=mu,draws=draws,logD=logD,beta=beta,weights=w,
                        bank=bank,fixed=fixed,nominal=nominal,sites=SITES)
    # Independent interpolation / resolution checks at off-grid D, same closure.
    rng=np.random.default_rng(SEED);checks=[]
    for i,j in [(0,0),(3,2),(7,4),(12,1),(15,3)]:
        d=float(rng.uniform(logD[0],logD[-1]))
        interp=CubicSpline(logD,bank[i,j],axis=0)(d)
        direct=forward(q,draws[i],beta[j],d)
        fine=forward(q,draws[i],beta[j],d,n=480,steps=480)
        checks.append(dict(closure=i,beta_index=j,logD=d,interpolation_max_rel=float(np.max(abs(np.exp(interp-direct)-1))),
                           refinement_max_rel=float(np.max(abs(np.exp(direct-fine)-1)))))
    cases=load();anchor=cases['UIH16'];gp=train(cases,list(cases),'baseline')
    fq,_,fresh=sample_reference(gp,anchor['rp'],16,'UIH',N,SEED+7,knots=len(q))
    np.testing.assert_allclose(fq,q,atol=1e-12)
    truth_cases=[]
    for k,name in enumerate(SCENARIOS):
        rng=np.random.default_rng(SEED+100+k)
        for i in range(N):
            r=float(rng.uniform(*LOG_RHO_W));d=float(rng.uniform(logD[0],logD[-1]))
            ix=None;bi=None
            if k==0:
                ix=int(rng.integers(NC));bi=int(rng.choice(len(beta),p=w));g=draws[ix];b=float(beta[bi])
            elif k==1:
                g=fresh[i];b=float(rng.normal(-.1,.1))
            else:g=mu;b=0.
            # Direct finer forward truth, including matched-bank scenario:
            # no inverse-table interpolation is used to generate observations.
            current=10**r*np.exp(forward(q,g,b,d,k==2,n=480,steps=480))
            obs=current+np.hypot(1e-12,.05*current)*rng.standard_normal(len(current))
            truth_cases.append(dict(scenario=name,seed=i,truth=[r,d],beta_truth=None if k==2 else b,
                  closure_index=ix,beta_index=bi,observations=obs.tolist(),true_current=current.tolist()))
        print('truth',name,flush=True)
    models=make_models(logD,bank,fixed,nominal,beta,w);rows=[]
    for arm,m in models.items():
        rows.extend(assess(m,c,arm) for c in truth_cases)
        print('inference',arm,flush=True)
    summary={name:{arm:summarize([r for r in rows if r['scenario']==name and r['arm']==arm])
                   for arm in ARMS} for name in SCENARIOS}
    # Paired bootstrap over whole synthetic truths (not individual measurements).
    rng=np.random.default_rng(SEED+500);paired={}
    for name in SCENARIOS:
        paired[name]={}
        a=[r for r in rows if r['scenario']==name and r['arm']=='joint']
        for arm in ARMS[:-1]:
            b=[r for r in rows if r['scenario']==name and r['arm']==arm]
            assert [r['seed'] for r in a]==[r['seed'] for r in b]
            delta=np.column_stack([np.array([r['err'] for r in a])**2-np.array([r['err'] for r in b])**2,
                                   np.array([r['holdout_logscore'] for r in a])-np.array([r['holdout_logscore'] for r in b])])
            boot=delta[rng.integers(N,size=(4000,N))].mean(axis=1)
            paired[name][arm]=dict(mean=delta.mean(axis=0).tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).tolist())
    # Sensitivity to physical grid and finite reference bank, on 12 fixed truths.
    del models
    subset=[c for c in truth_cases if c['seed'] in (0,15,30,45)]
    base_rows=[r for r in rows if r['arm']=='joint' and r['seed'] in (0,15,30,45)]
    sens={}
    for label,nr,nd,nc in [('fine_grid',181,81,NC),('half_bank',121,61,NC//2)]:
        m=make_models(logD,bank,fixed,nominal,beta,w,nr,nd,nc)['joint']
        rr=[assess(m,c,'joint') for c in subset]
        delta=np.array([r['mean'] for r in rr])-np.array([r['mean'] for r in base_rows])
        sens[label]=dict(grid=[nr,nd],reference_curves=nc,max_mean_shift=np.max(abs(delta),axis=0).tolist(),
                         rows=rr)
        del m
    result=dict(scope='synthetic joint inference conditional on assumed thermal-to-oil transfer; no experimental validation',
        n_per_scenario=N,seed=SEED,sites=SITES,holdout=HOLDOUT,grid=[121,61],
        reference_bank=NC,beta_nodes=beta.tolist(),beta_weights=w.tolist(),
        forward_sha256=hashlib.sha256((OUT/'forward.npz').read_bytes()).hexdigest(),
        high_schmidt_sha256=hashlib.sha256((ROOT/'results/high_schmidt/study.json').read_bytes()).hexdigest(),
        table_checks=checks,truth_cases=truth_cases,rows=rows,summary=summary,paired=paired,sensitivity=sens)
    (OUT/'study.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    x=np.arange(len(SCENARIOS));width=.18
    for i,arm in enumerate(ARMS):
        v=[summary[n][arm] for n in SCENARIOS]
        ax[0].bar(x+(i-1.5)*width,[r['rmse'][1] for r in v],width,label=arm)
        ax[1].bar(x+(i-1.5)*width,[r['coverage90'][1] for r in v],width,label=arm)
    for a in ax:a.set_xticks(x,SCENARIOS,rotation=15)
    ax[0].set_ylabel('Diffusivity RMSE (log10)');ax[1].set_ylabel('90% interval coverage');ax[1].axhline(.9,ls='--',color='k');ax[0].legend(fontsize=8)
    fig.savefig(OUT/'inverse_comparison.png',dpi=180);plt.close(fig)
    print('JOINT_SUMMARY '+json.dumps(summary),flush=True)
    return result
if __name__=='__main__':run()
