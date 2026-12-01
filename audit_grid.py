"""Off-grid synthetic truth, sensitivity of posterior moments to grid spacing."""
import json
from pathlib import Path
import numpy as np
from chargeflow.inference import grid,predictions,update,DESIGNS
from chargeflow.physics import current
rows=[]
for noise in [10.,100.]:
    for n in [21,41,81,161]:
        theta=grid(n); mu=predictions(theta); p=np.ones(len(theta))/len(theta)
        for j in [0,24,7]:
            u,l=DESIGNS[j]; p=update(p,mu[j],current(u,l,10**-7.37,10**-3.23)*1e12,noise=noise)
        mean=p@theta
        rows.append(dict(noise_pA=noise,grid_n=n,mean=mean.tolist(),sd=np.sqrt(p@((theta-mean)**2)).tolist()))
Path('results/grid_audit.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
