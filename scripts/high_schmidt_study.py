"""Conditional extrapolation sensitivity: matched GP draws, explicit transfer drift."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.high_schmidt import TransferredClosure,sample_reference,cubic_layer
from chargeflow.transport import ChargeModel
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from scripts.probabilistic_closure_study import load,train
from chargeflow.scalar_closure import scalar_eddy_plus

OUT=ROOT/'results/high_schmidt'
U=(1.5,3.,6.);L=(.5,3.,12.,30.);N=64;SEED=89021
SCENARIOS=('frozen','suppressed','amplified','uncertain')
def simulate(f,fluid=OIL,n=400,steps=400):
    result=[];rp=[];cross=[]
    for u in U:
        m=ChargeModel(fluid,.04,u,n=n,eddy_function=f)
        _,rho=m.march(L,steps=steps)
        if not np.isfinite(rho).all() or rho.min()<-1e-8 or rho.max()>1+1e-8:
            raise RuntimeError('invalid charge solution')
        result.append([float(m.current(a)) for a in rho])
        rp.append(m.flow.Rp)
        if isinstance(f,TransferredClosure):cross.append(f.crossover(fluid.Sc,m.flow.Rp))
    return np.array(result),rp,cross

def quantiles(a):
    return np.quantile(np.asarray(a),[.05,.5,.95],axis=0).tolist()

def run():
    cases=load();anchor=cases['UIH16'];rp,pr=anchor['rp'],anchor['pr']
    model=train(cases,list(cases),'baseline')
    q,mu,draws=sample_reference(model,rp,pr,'UIH',N,SEED)
    rng=np.random.default_rng(SEED+1)
    betas={'frozen':np.zeros(N),'suppressed':np.full(N,-.15),
           'amplified':np.full(N,.15),'uncertain':rng.normal(-.10,.10,N)}
    rows=[];refine=[]
    for scenario in SCENARIOS:
        for i,(g,beta) in enumerate(zip(draws,betas[scenario])):
            f=TransferredClosure(q,g,OIL.Sc,pr,beta)
            current,Rp,cross=simulate(f)
            delta,resistance=cubic_layer(OIL.Sc,f.a)
            rows.append(dict(scenario=scenario,draw=i,beta=float(beta),a=float(f.a),
                  crossover_asymptotic=delta,crossover=cross,planar_resistance=resistance,
                  current=current.tolist()))
            if i in (0,15,31,63):
                fine,_,_=simulate(f,n=800,steps=800)
                refine.append(dict(scenario=scenario,draw=i,max_rel=float(np.max(abs(fine/current-1)))))
        print(scenario,flush=True)
    baseline={}
    for c in ('nominal','cubic','scalar_cubic'):
        a,_,_=simulate(lambda y,r:scalar_eddy_plus(y,r,c))
        baseline[c]=a.tolist()
    summary={}
    for name in SCENARIOS:
        rr=[r for r in rows if r['scenario']==name]
        summary[name]={k:quantiles([r[k] for r in rr]) for k in ('current','crossover','crossover_asymptotic','a','planar_resistance')}
        summary[name]['max_crossover_ratio_error']=max(float(np.max(abs(np.asarray(r['crossover'])/r['crossover_asymptotic']-1))) for r in rr)
    # Local log10-current sensitivity at reference median, frozen transfer.
    # D varies at fixed conductivity; the transfer coefficient perturbation
    # multiplies the entire closure; q_wall sensitivity is exactly one.
    h=.01
    def logcurrent(dlog,alog):
        fluid=OIL.with_D(OIL.D*10**dlog)
        f=TransferredClosure(q,mu+alog,fluid.Sc,pr)
        return np.log10(simulate(f,fluid)[0].ravel())
    jac=np.column_stack([np.ones(12),(logcurrent(h,0)-logcurrent(-h,0))/(2*h),(logcurrent(0,h)-logcurrent(0,-h))/(2*h)])
    sv=np.linalg.svd(jac,compute_uv=False)
    ident=dict(columns=['log10_wall_charge','log10_molecular_D','log10_uniform_closure_multiplier'],
        jacobian=jac.tolist(),singular_values=sv.tolist(),condition_number=float(sv[0]/sv[-1]),
        D_closure_column_cosine=float(jac[:,1]@jac[:,2]/(np.linalg.norm(jac[:,1])*np.linalg.norm(jac[:,2]))))
    # Historical field first_training_y stores z, the transformed wall coordinate.
    # Retain this field for exact replay of the archived numerical records.
    result=dict(scope='conditional thermal-to-oil sensitivity; not calibrated electrical posterior',seed=SEED,draws_per_scenario=N,
        reference=dict(case='UIH16',Pr=pr,Re_tau=rp,first_training_y=float(10**anchor['x'][:,0].min()-1)),
        source_hashes={k:v['sha256'] for k,v in cases.items()},oil=dict(Sc=OIL.Sc,D=OIL.D,tau=OIL.tau),
        velocity=list(U),length=list(L),target_Re_tau=Rp,reference_q=q.tolist(),reference_mean=mu.tolist(),
        reference_draws=draws.tolist(),baseline=baseline,rows=rows,summary=summary,refinement=refine,local_sensitivity=ident)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'study.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    for name in SCENARIOS:
        a=np.array(summary[name]['current'])[:,1,:]
        line,=ax.loglog(L,a[1],'-o',label=name)
        ax.fill_between(L,a[0],a[2],color=line.get_color(),alpha=.12)
    ax.loglog(L,np.array(baseline['nominal'])[1],'k--',label='nominal deterministic')
    ax.set(xlabel='Pipe length (m)',ylabel='Current per unit wall charge (m³/s)',title='3 m/s: conditional transfer sensitivity (not calibrated intervals)');ax.legend()
    fig.savefig(OUT/'current.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.boxplot([[r['crossover'][1] for r in rows if r['scenario']==name] for name in SCENARIOS],tick_labels=SCENARIOS,showfliers=False)
    ax.axhline(.2,ls='--',label='minimum allowed training y+');ax.set_yscale('log');ax.set(ylabel='Crossover wall distance y+',title='Molecular / turbulent diffusivity crossover');ax.legend()
    fig.savefig(OUT/'crossover.png',dpi=180);plt.close(fig)
    print('TRANSFER_SUMMARY '+json.dumps(dict(summary=summary,baseline=baseline,max_refine=max(r['max_rel'] for r in refine),local_sensitivity=ident)),flush=True)
    return result
if __name__=='__main__':run()
