import json,csv
from pathlib import Path
import numpy as np
from scipy.stats import kstest
from chargeflow.physics import resting_layer,weak_exact,TAU,NU,R
from chargeflow.inference import *
P=Path('results'); P.mkdir(exist_ok=True)
theta=grid(41); mu=predictions(theta); tables=eig_tables(mu)
# Equal-budget comparison; mismatch only changes the synthetic truth exponent.
rows=[]
for scenario in ['matched','misspecified']:
    truth=predictions(theta,exponent=0.3) if scenario=='misspecified' else None
    for s in range(60):
        for method in ['eig','fixed','random']:
            rows.append(dict(scenario=scenario,**run_trial(theta,mu,tables,s,method,truth)))
summary={}
for scenario in ['matched','misspecified']:
    summary[scenario]={}
    for method in ['eig','fixed','random']:
        r=[x for x in rows if x['scenario']==scenario and x['strategy']==method]
        summary[scenario][method]={'mean_entropy_reduction_nats':float(np.log(len(theta))-np.mean([x['entropy'][-1] for x in r])),'mean_rmse_log10':float(np.mean([x['rmse'] for x in r])),'mean_squared_rmse_log10':float(np.mean([x['rmse']**2 for x in r])),'pit_ks_p':[float(kstest([x['pit'][j] for x in r],'uniform').pvalue) for j in range(2)]}
    e=[x for x in rows if x['scenario']==scenario and x['strategy']=='eig']
    for method in ['fixed','random']:
        b=[x for x in rows if x['scenario']==scenario and x['strategy']==method]
        delta=np.array([y['entropy'][-1]-x['entropy'][-1] for x,y in zip(e,b)])
        rng=np.random.default_rng(2026); boot=rng.choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
        summary[scenario]['eig_vs_'+method]={'mean_paired_entropy_advantage_nats':float(delta.mean()),'bootstrap_95_percent':np.quantile(boot,[.025,.975]).tolist(),'fraction_positive':float((delta>0).mean())}
qwall=resting_layer().y[0,-1]
summary['physics']={'relaxation_s':TAU,'synthetic_re_range':[float(DESIGNS[:,0].min()*2*R/NU),float(DESIGNS[:,0].max()*2*R/NU)],'resting_published_wall':11.32,'computed_wall':float(qwall),'relative_discrepancy':float(qwall/11.32-1),'tolerance_study':[float(resting_layer(rtol=t).y[0,-1]) for t in [1e-6,1e-9,1e-12]],'initial_eig_choice':DESIGNS[int(np.argmax(eig(np.full(len(theta),1/len(theta)),tables)))].tolist()}
(P/'summary.json').write_text(json.dumps(summary,indent=2)); (P/'trials.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(summary,indent=2))
