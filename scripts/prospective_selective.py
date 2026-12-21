"""Prospective synthetic selective inference, using the frozen joint inverse bank."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import joint_inverse_study as j
from chargeflow.selective import selective_metrics
from chargeflow.trust import screen_diffusivity

SEED=731904
N=60


def run(table,output):
    table=Path(table)
    with np.load(table,allow_pickle=False) as a:
        q,mu,draws,logD,beta,w,bank,fixed,nominal=[a[k] for k in
            ("q","mu","draws","logD","beta","weights","bank","fixed","nominal")]
        if a["sites"].tolist()!=j.SITES:
            raise ValueError("unexpected observation plan")
    m=j.make_models(logD,bank,fixed,nominal,beta,w)["joint"]
    cases=j.load()
    gp=j.train(cases,list(cases),"baseline")
    fq,_,fresh=j.sample_reference(gp,cases["UIH16"]["rp"],16,"UIH",N,SEED+7,knots=len(q))
    np.testing.assert_allclose(fq,q,atol=1e-12)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(seed=SEED,n=N,threshold=1.,pit=[.05,.95],sites=j.SITES,
                  table_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    rows=[]
    for k,name in enumerate(j.SCENARIOS):
        rng=np.random.default_rng(SEED+100+k)
        for i in range(N):
            r=float(rng.uniform(*j.LOG_RHO_W))
            d=float(rng.uniform(logD[0],logD[-1]))
            if k==0:
                g=draws[rng.integers(len(draws))]
                b=float(rng.choice(beta,p=w))
            elif k==1:
                g=fresh[i];b=float(rng.normal(-.1,.1))
            else:
                g=mu;b=0.
            current=10**r*np.exp(j.forward(q,g,b,d,k==2,n=480,steps=480))
            y=current+np.hypot(1e-12,.05*current)*rng.standard_normal(len(current))
            p5=m.posterior(list(enumerate(y[:5])))
            s5=m.summaries(p5,np.array([r,d]))
            pit,_=m.predictive(p5,5,y[5])
            s6=m.summaries(m.posterior(list(enumerate(y))),np.array([r,d]))
            for policy,s,accepted,cost in (
                ("all5",s5,True,5),
                ("width5",s5,screen_diffusivity(s5["width90"][1]).accepted,5),
                ("all6",s6,True,6),
                ("predictive6",s5,screen_diffusivity(s5["width90"][1],pit).accepted,6)):
                rows.append(dict(scenario=name,case=i,policy=policy,truth=d,
                                 estimate=float(s["mean"][1]),accepted=accepted,cost=cost,
                                 covered=bool(s["covered90"][1]),width=float(s["width90"][1])))
        print("SCENARIO",name,flush=True)
    summary=[]
    for name in j.SCENARIOS:
        for policy in ("all5","width5","all6","predictive6"):
            a=[r for r in rows if r["scenario"]==name and r["policy"]==policy]
            s=selective_metrics(*[[r[key] for r in a] for key in ("truth","estimate","accepted","cost")])
            kept=[r for r in a if r["accepted"]]
            summary.append(dict(scenario=name,policy=policy,**s,
                                conditional_interval_coverage=sum(r["covered"] for r in kept)/len(kept) if kept else None))
    (output/"records.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    run(a.table,a.output)
