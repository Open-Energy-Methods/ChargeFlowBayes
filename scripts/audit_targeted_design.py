"""Offline pilot integrity and combined acquisition-resolution stress test.

No policy is reoptimized; all histories are fixed before scoring.
Regret is relative to the specified finer discrete reference, not exact EIG.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.targeted_design import TargetedDesign,channel_scores,OBJECTIVES
from scripts.targeted_design_study import build_model,HOLD,LEGACY,SCENARIOS
OUT=ROOT/'results/targeted_design'
CONFIGS={'base':(8,25,21,98),'combined':(16,41,31,194),'combined_bins':(16,41,31,386)}

def integrity(s):
    assert len(s['truths'])==90 and len(s['rows'])==630
    truth={(r['scenario'],r['seed']):r for r in s['truths']}
    assert len(truth)==90 and len({(r['scenario'],r['seed'],r['arm']) for r in s['rows']})==630
    for r in s['rows']:
        t=truth[r['scenario'],r['seed']]
        np.testing.assert_array_equal(t['truth'],r['truth'])
        assert len(t['observations'])==len(t['true_current'])==25
        assert np.isfinite(t['observations']).all() and (np.asarray(t['true_current'])>0).all()
        js=r['chosen'];assert len(js)==len(set(js))==5 and HOLD not in js and all(0<=j<25 for j in js)
        if r['arm']=='legacy_fixed':assert js==s['legacy']
        elif r['arm'].endswith('_fixed'):assert js==s['plans'][r['arm'].removesuffix('_fixed')]
        np.testing.assert_allclose(np.asarray(r['mean'])-r['truth'],r['err'],atol=1e-12)
        b=np.asarray(r['bounds90']);v=np.asarray(r['truth'])
        np.testing.assert_array_equal((b[:,0]<=v)&(v<=b[:,1]),r['covered90'])
        np.testing.assert_allclose(b[:,1]-b[:,0],r['width90'],atol=1e-12)
        assert 0<=r['holdout_pit']<=1
    for n,arms in s['summary'].items():
        for arm,v in arms.items():
            rr=[r for r in s['rows'] if r['scenario']==n and r['arm']==arm]
            assert len(rr)==30 and {r['seed'] for r in rr}==set(range(30))
            np.testing.assert_allclose(np.sqrt(np.mean(np.asarray([r['err'] for r in rr])**2,axis=0)),v['rmse'])
            np.testing.assert_allclose(np.mean([r['covered90'] for r in rr],axis=0),v['coverage90'])
            np.testing.assert_allclose(np.mean([r['width90'] for r in rr],axis=0),v['width90'])
            np.testing.assert_allclose(np.mean([r['holdout_logscore'] for r in rr]),v['holdout_logscore'])
            np.testing.assert_allclose(np.mean([.05<=r['holdout_pit']<=.95 for r in rr]),v['holdout_coverage90'])
    return truth

def paired_targets(s):
    rng=np.random.default_rng(9213110);out={}
    for n in SCENARIOS:
        out[n]={}
        for target in ('physical','diffusivity'):
            a=sorted([r for r in s['rows'] if r['scenario']==n and r['arm']==target+'_adaptive'],key=lambda x:x['seed'])
            b=sorted([r for r in s['rows'] if r['scenario']==n and r['arm']=='joint_adaptive'],key=lambda x:x['seed'])
            assert [r['seed'] for r in a]==[r['seed'] for r in b]
            d=np.column_stack([np.asarray([r['err'] for r in a])**2-np.asarray([r['err'] for r in b])**2,
                               np.asarray([r['holdout_logscore'] for r in a])-np.asarray([r['holdout_logscore'] for r in b])])
            boot=d[rng.integers(len(d),size=(4000,len(d)))].mean(axis=1)
            out[n][target+'_minus_joint']=dict(mean=d.mean(axis=0).tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).tolist())
    return out

def histories(truth):
    # Prior plus two fixed legacy histories for each scenario, chosen by seed
    # rather than pilot performance. Not an independent set of truth cases.
    out=[dict(label='prior',obs=[])]
    for name in SCENARIOS:
        for seed,depth in [(5,1),(20,4)]:
            t=truth[name,seed]
            out.append(dict(label=f'{name}:{seed}:{depth}',obs=[(j,t['observations'][j]) for j in LEGACY[:depth]]))
    return out

def score_histories(m,hist,bins):
    des=TargetedDesign(m,bins,False);ps=[m.posterior(h['obs']) for h in hist]
    scores=np.full((len(hist),3,25),np.nan)
    for j in range(25):
        if j==HOLD:continue
        c,hc=des.channel(j)
        for i,(p,h) in enumerate(zip(ps,hist)):
            if j in [a for a,_ in h['obs']]:continue
            scores[i,:,j]=channel_scores(p,c,hc)
        del c,hc
    finite=np.isfinite(scores)
    assert np.all(scores[finite]>=-1e-5)
    assert np.nanmax(np.diff(scores,axis=1))<=1e-5
    return scores

def compare(base,ref):
    out={}
    for t,name in enumerate(OBJECTIVES):
        a=base[:,t];b=ref[:,t]
        assert np.array_equal(np.isnan(a),np.isnan(b))
        ja=np.nanargmax(a,axis=1);jb=np.nanargmax(b,axis=1)
        regret=b[np.arange(len(b)),jb]-b[np.arange(len(b)),ja]
        gap=np.sort(np.where(np.isnan(b),-np.inf,b),axis=1)[:,-1]-np.sort(np.where(np.isnan(b),-np.inf,b),axis=1)[:,-2]
        out[name]=dict(changed=int(np.sum(ja!=jb)),count=len(a),base_choices=ja.tolist(),reference_choices=jb.tolist(),
            regret_nats=regret.tolist(),max_regret_nats=float(regret.max()),reference_gap_nats=gap.tolist(),
            max_score_shift_nats=float(np.nanmax(abs(a-b))))
    return out

def run():
    path=OUT/'study.json';s=json.loads(path.read_text());truth=integrity(s);hist=histories(truth)
    with np.load(OUT/'forward.npz') as z:
        arrays={}
        for name,(nc,nr,nd,bins) in CONFIGS.items():
            m=build_model(z['logD'],z['bank'],z['beta'],z['weights'],nc,nr,nd)
            arrays[name]=score_histories(m,hist,bins)
            print(name,flush=True);del m
    comparisons={name:compare(arrays[a],arrays[b]) for name,a,b in [
        ('base_to_combined','base','combined'),('base_to_combined_bins','base','combined_bins'),
        ('combined_to_combined_bins','combined','combined_bins')]}
    result=dict(scope='fixed-history numerical sensitivity, not policy convergence; five beta nodes unchanged',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),configs=CONFIGS,histories=hist,
        comparisons=comparisons,paired_targets=paired_targets(s),
        scores={k:np.where(np.isfinite(v),v,None).tolist() for k,v in arrays.items()})
    (OUT/'refinement_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(comparisons),flush=True)
    return result
if __name__=='__main__':run()
