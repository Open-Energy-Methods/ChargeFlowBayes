"""Replay all stored observations at finer posterior quadrature, no policy rerun."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.robust_design_study import problems,summarize,NAMES
from chargeflow.model_average import ModelAverage
if __name__=='__main__':
    p=ROOT/'results/robust_design';r=json.loads((p/'study.json').read_text());m=problems(161,121);a=ModelAverage(m[:2]);rows=[];diff=[]
    for row in r['rows']:
        obs=list(zip(row['chosen'],row['observations']));q=a.posterior(obs);z=m[0].posterior(obs) if row['strategy'].startswith('nominal') else a.marginal(q);s=m[0].summaries(z,np.array(row['truth']));new=dict(row) ; new.update(s);new['entropy']=m[0].entropy_reduction(z);new['model_mass']=None if row['model_mass'] is None else a.model_mass(q).tolist();rows.append(new);diff.append(np.abs(np.array(s['mean'])-row['mean']))
    summary={n:{st:summarize([x for x in rows if x['scenario']==n and x['strategy']==st]) for st in r['summary'][n]} for n in NAMES}
    out=dict(grid=[161,121],scope='posterior replay only, selection not repeated',max_mean_shift=np.max(diff,axis=0).tolist(),median_mean_shift=np.median(diff,axis=0).tolist(),summary=summary)
    (p/'posterior_refinement.json').write_text(json.dumps(out,indent=2)+'\n');print(out['max_mean_shift'],out['median_mean_shift'])
