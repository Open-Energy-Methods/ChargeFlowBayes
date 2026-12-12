"""Equal-budget pilot: target-specific adaptive and independently optimized fixed plans.

All observations synthetic; 25 candidate conditions, one reserved holdout.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.bayes import DESIGNS,LOG_RHO_W
from chargeflow.joint_inverse import JointInverse
from chargeflow.targeted_design import TargetedDesign,OBJECTIVES
from chargeflow.transport import ChargeModel
from chargeflow.high_schmidt import TransferredClosure,sample_reference
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from chargeflow.scalar_closure import scalar_eddy_plus
from scripts.probabilistic_closure_study import load,train
from scripts.joint_inverse_study import summarize

OUT=ROOT/'results/targeted_design'
SEED=921310;N=30;NT=24;NC=16;HOLD=18;LEGACY=[24,4,19,23,3]
SCENARIOS=('matched_design_bank','fresh_transfer','excluded_quartic')

def forward(q,g,beta,d,nominal=False,n=240,steps=240):
    fl=OIL.with_D(10**d)
    f=(lambda y,r:scalar_eddy_plus(y,r,'nominal')) if nominal else TransferredClosure(q,g,fl.Sc,16,beta)
    out=np.empty(25)
    for u in np.unique(DESIGNS[:,0]):
        ix=np.flatnonzero(DESIGNS[:,0]==u)
        m=ChargeModel(fl,.04,float(u),n=n,eddy_function=f)
        _,rho=m.march(DESIGNS[ix,1],steps=steps)
        out[ix]=[m.current(a) for a in rho]
    if not np.isfinite(out).all() or np.any(out<=0):raise RuntimeError('invalid forward current')
    return np.log(out)

def build_model(logD,bank,beta,w,nc,nr,nd):
    return JointInverse(logD,bank[:nc].reshape(-1,len(logD),25),np.tile(w/nc,nc),np.tile(beta,nc),nr,nd)

def update(m,p,j,y):
    with np.errstate(divide='ignore'):
        lp=np.log(p)-.5*((y-m.mu[j])/m.sd[j])**2-m.logsd[j]
    return np.exp(lp-logsumexp(lp))

def select(s):
    return int(np.argmax(s))

def train_fixed(m,designer,observations,obj):
    # Independent prior-predictive campaigns; greedy expected conditional MI
    # after previously committed fixed measurements, not oracle/test tuning.
    p=[m.prior.copy() for _ in observations];seq=[];trace=[]
    for step in range(5):
        if step==0:s=designer.scores(m.prior,[HOLD])[obj]
        else:s=np.mean([designer.scores(a,[HOLD]+seq)[obj] for a in p],axis=0)
        j=select(s);trace.append(float(s[j]));seq.append(j)
        p=[update(m,a,j,y[j]) for a,y in zip(p,observations)]
    return seq,trace

def choose(m,designer,y,obj):
    p=m.prior.copy();seq=[]
    for _ in range(5):
        j=select(designer.scores(p,[HOLD]+seq)[obj]);seq.append(j)
        p=update(m,p,j,y[j])
    return seq

def prior_observations(m,n,seed):
    rng=np.random.default_rng(seed);ix=rng.choice(m.prior.size,n,p=m.prior.ravel())
    mu=m.mu.reshape(25,-1)[:,ix].T;sd=m.sd.reshape(25,-1)[:,ix].T
    return mu+sd*rng.standard_normal(mu.shape)

def assess(m,c,arm,seq):
    y=c['observations'];p=m.posterior([(j,y[j]) for j in seq])
    v=m.summaries(p,np.asarray(c['truth']));pit,lp=m.predictive(p,HOLD,y[HOLD])
    return dict(scenario=c['scenario'],seed=c['seed'],arm=arm,chosen=list(seq),truth=c['truth'],
                holdout_pit=pit,holdout_logscore=lp,beta_truth=c['beta_truth'],
                beta_covered90=None if c['beta_truth'] is None else bool(v['beta_bounds90'][0]<=c['beta_truth']<=v['beta_bounds90'][1]),**v)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    z=np.load(ROOT/'results/joint_inverse/forward.npz')
    q=z['q'];mu=z['mu'];draws=z['draws'];d=z['logD'];beta=z['beta'];w=z['weights']
    bank=np.empty((NC,len(beta),len(d),25))
    for i,g in enumerate(draws):
        for j,b in enumerate(beta):bank[i,j]=[forward(q,g,b,x) for x in d]
        print('table',i,flush=True)
    # Independent check on six shared sites; never silently replace old tables.
    # Axial marching can depend on requested output points.
    overlap=float(np.max(abs(np.exp(bank[:,:,:,z['sites']]-z['bank'])-1)))
    np.savez_compressed(OUT/'forward.npz',q=q,draws=draws,logD=d,beta=beta,weights=w,bank=bank,designs=DESIGNS)
    m=build_model(d,bank,beta,w,8,25,21);designer=TargetedDesign(m,98)
    training=prior_observations(m,NT,SEED+1)
    plans={};traces={}
    for i,name in enumerate(OBJECTIVES):
        plans[name],traces[name]=train_fixed(m,designer,training,i)
        print('fixed',name,plans[name],flush=True)
    cases=load();anchor=cases['UIH16'];gp=train(cases,list(cases),'baseline')
    fq,_,fresh=sample_reference(gp,anchor['rp'],16,'UIH',N,SEED+7,knots=len(q))
    np.testing.assert_allclose(q,fq,atol=1e-12)
    truths=[]
    for k,name in enumerate(SCENARIOS):
        rng=np.random.default_rng(SEED+100+k)
        for i in range(N):
            r=float(rng.uniform(*LOG_RHO_W));x=float(rng.uniform(d[0],d[-1]))
            if k==0:g=draws[int(rng.integers(8))];b=float(rng.choice(beta,p=w))
            elif k==1:g=fresh[i];b=float(rng.normal(-.1,.1))
            else:g=mu;b=0.
            current=10**r*np.exp(forward(q,g,b,x,k==2,n=480,steps=480))
            y=current+np.hypot(1e-12,.05*current)*rng.standard_normal(25)
            truths.append(dict(scenario=name,seed=i,truth=[r,x],beta_truth=None if k==2 else b,observations=y.tolist(),true_current=current.tolist()))
        print('truth',name,flush=True)
    sequences=[]
    for c in truths:
        y=c['observations'];s={}
        for i,name in enumerate(OBJECTIVES):
            s[name+'_adaptive']=choose(m,designer,y,i);s[name+'_fixed']=plans[name]
        s['legacy_fixed']=LEGACY
        sequences.append(s)
        if c['seed']%10==0:print('policy',c['scenario'],c['seed'],flush=True)
    # All arms are assessed on a common finer posterior, never the cheap policy grid.
    # Store a small independent decision-refinement audit on fixed histories.
    histories=[[],[(24,truths[0]['observations'][24])],
               [(j,truths[31]['observations'][j]) for j in LEGACY[:2]],
               [(j,truths[62]['observations'][j]) for j in LEGACY[:4]]]
    del designer
    decisions={}
    for name,nc,nr,nd,bins in [('base',8,25,21,98),('bins',8,25,21,194),('grid',8,41,31,98),('bank',16,25,21,98)]:
        a=build_model(d,bank,beta,w,nc,nr,nd);des=TargetedDesign(a,bins,False);ss=[]
        for h in histories:
            v=des.scores(a.posterior(h),[HOLD]+[j for j,_ in h])
            ss.append(dict(chosen=v.argmax(axis=1).tolist(),scores=[[float(x) if np.isfinite(x) else None for x in row] for row in v]))
        decisions[name]=ss;del des,a
    del m
    fine=build_model(d,bank,beta,w,16,81,41)
    rows=[assess(fine,c,arm,seq) for c,s in zip(truths,sequences) for arm,seq in s.items()]
    arms=list(sequences[0]);summary={n:{a:summarize([r for r in rows if r['scenario']==n and r['arm']==a]) for a in arms} for n in SCENARIOS}
    paired={};rng=np.random.default_rng(SEED+900)
    for n in SCENARIOS:
        paired[n]={}
        for target in OBJECTIVES:
            for comp in (target+'_fixed','legacy_fixed'):
                a=[r for r in rows if r['scenario']==n and r['arm']==target+'_adaptive']
                b=[r for r in rows if r['scenario']==n and r['arm']==comp]
                delta=np.asarray([r['err'] for r in a])**2-np.asarray([r['err'] for r in b])**2
                boot=delta[rng.integers(N,size=(4000,N))].mean(axis=1)
                paired[n][target+'_adaptive minus '+comp]=dict(mean=delta.mean(axis=0).tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).tolist())
    result=dict(scope='equal-cost synthetic pilot, marginal information on quantized observations; continuous inference',
        seed=SEED,n_per_scenario=N,training_cases=NT,training_seed=SEED+1,design_grid=[25,21],design_bank=8,bins=98,
        assessment_grid=[81,41],assessment_bank=16,beta_nodes=beta.tolist(),beta_weights=w.tolist(),
        holdout=HOLD,designs=DESIGNS.tolist(),legacy=LEGACY,plans=plans,training_trace=traces,
        overlap_max_relative=overlap,forward_sha256=hashlib.sha256((OUT/'forward.npz').read_bytes()).hexdigest(),
        source_forward_sha256=hashlib.sha256((ROOT/'results/joint_inverse/forward.npz').read_bytes()).hexdigest(),
        truths=truths,rows=rows,summary=summary,paired=paired,decision_audit=decisions)
    (OUT/'study.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');x=np.arange(3)
    for i,arm in enumerate(arms):
        v=[summary[n][arm] for n in SCENARIOS]
        ax[0].bar(x+(i-3)*.11,[r['rmse'][1] for r in v],.11,label=arm)
        ax[1].bar(x+(i-3)*.11,[r['coverage90'][1] for r in v],.11,label=arm)
    for a in ax:a.set_xticks(x,SCENARIOS,rotation=12)
    ax[0].set_ylabel('D log10 RMSE');ax[1].set_ylabel('90% interval coverage');ax[1].axhline(.9,ls='--',color='k');ax[0].legend(fontsize=7)
    fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    print('TARGETED_SUMMARY '+json.dumps(summary),flush=True)
    return result
if __name__=='__main__':run()
