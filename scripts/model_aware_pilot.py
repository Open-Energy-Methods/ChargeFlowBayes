"""Exploratory pilot: 8 paired truths per scenario, no release-level claims."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.bayes import Problem,DESIGNS,FIXED
from chargeflow.model_average import ModelAverage

def run(n=8,M=48,n_rho=41,n_D=31):
    names=['nominal','cubic_wall']; models=[]
    for name in names:
        z=np.load(ROOT/'results/v02'/f'forward_{name}.npz'); models.append(Problem(z['log_D'],z['logG'],n_rho=n_rho,n_D=n_D))
    a=ModelAverage(models); nominal=models[0]; rows=[]
    # Recorded v0.2 adaptive schedules; same truth and noise seed as original.
    old=json.loads((ROOT/'results/v02/design_trials.json').read_text()); seq={(r['scenario'],r['seed']):r['chosen'] for r in old if r['strategy']=='eig'}
    for k,scen in enumerate(['matched','cubic_wall_truth']):
        for seed in range(n):
            rng=np.random.default_rng(seed);truth=nominal.sample_prior(rng,1)[0]; I=models[k].predict(truth)[0]; y=I+nominal.noise_sd(I)*rng.standard_normal(len(DESIGNS))
            for strategy in ['nominal_replay','bma_replay','bma_fixed','joint_adaptive']:
                obs=[];chosen=[];p=a.posterior([]);erng=np.random.default_rng(90000+seed)
                for i in range(5):
                    if strategy=='joint_adaptive':j=int(np.argmax(a.eig(p,erng,M=M,exclude=chosen)))
                    elif strategy=='bma_fixed':j=FIXED[i]
                    else:j=seq[scen,seed][i]
                    chosen.append(j);obs.append((j,y[j]));p=a.posterior(obs)
                m=nominal.posterior(obs) if strategy=='nominal_replay' else a.marginal(p)
                s=nominal.summaries(m,truth)
                rows.append(dict(scenario=scen,seed=seed,strategy=strategy,chosen=chosen,truth=truth.tolist(),model_mass=None if strategy=='nominal_replay' else a.model_mass(p).tolist(),entropy=nominal.entropy_reduction(m),**s))
    summary={}
    for scen in ['matched','cubic_wall_truth']:
        summary[scen]={}
        for st in ['nominal_replay','bma_replay','bma_fixed','joint_adaptive']:
            r=[x for x in rows if x['scenario']==scen and x['strategy']==st];summary[scen][st]=dict(rmse=np.sqrt(np.mean(np.array([x['err'] for x in r])**2,axis=0)).tolist(),coverage90=np.mean([x['covered90'] for x in r],axis=0).tolist(),entropy=float(np.mean([x['entropy'] for x in r])),mean_model_mass=None if st=='nominal_replay' else np.mean([x['model_mass'] for x in r],axis=0).tolist())
    return dict(status='exploratory synthetic pilot; coarse grid; no G2 or release-level claims',n_per_scenario=n,M=M,grid=[n_rho,n_D],models=names,summary=summary,rows=rows)
if __name__=='__main__':
    out=ROOT/'results'/'model_aware_pilot.json';r=run();out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['summary'],indent=2))
