"""One-factor numerical convergence on fixed synthetic cases, not physical validation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.interpolate import CubicSpline
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import joint_inverse_study as j
from chargeflow.joint_inverse import JointInverse
from chargeflow.trust import screen_diffusivity

SEED=437021
CONFIGS=((8,5,240,13,121,61),(16,5,240,13,121,61),
         (32,5,240,13,121,61),(64,5,240,13,121,61),
         (16,3,240,13,121,61),(16,9,240,13,121,61),
         (16,15,240,13,121,61),(16,5,120,13,121,61),
         (16,5,480,13,121,61),(16,5,960,13,121,61),
         (16,5,240,25,121,61),(16,5,240,13,61,31),
         (16,5,240,13,181,91))
BASE=CONFIGS[1]


def run(index,output,truth_path):
    config=CONFIGS[index]
    nc,nb,n,ng,nr,nd=config
    source=ROOT/"results/high_schmidt/study.json"
    archived=ROOT/"results/joint_inverse/forward.npz"
    with np.load(archived,allow_pickle=False) as a:
        q,mu,old,oldD,oldB,oldW,oldBank=[a[k] for k in ("q","mu","draws","logD","beta","weights","bank")]
    high=json.loads(source.read_text())
    draws=np.array(high["reference_draws"][:64])
    if len(draws)!=64 or not np.array_equal(draws[:len(old)],old):
        raise ValueError("archived bank inconsistent")
    if truth_path is None:
        raise ValueError("frozen truth file required")
    lock=json.loads(Path(truth_path).read_text())
    if lock["seed"]!=SEED or lock["source_sha256"]!=hashlib.sha256(source.read_bytes()).hexdigest() or lock["table_sha256"]!=hashlib.sha256(archived.read_bytes()).hexdigest():
        raise ValueError("truth provenance mismatch")
    truths=lock["truths"]
    if [t["case"] for t in truths]!=list(range(12)):
        raise ValueError("invalid frozen truth cases")
    logD=np.linspace(oldD[0],oldD[-1],ng)
    nodes,w=roots_hermitenorm(nb);w=w/w.sum();beta=-.1+.1*nodes
    bank=np.empty((nc,nb,ng,len(j.SITES)))
    for i in range(nc):
        for k,b in enumerate(beta):
            if n==240 and ng==13 and nb==5 and i<len(old):
                bank[i,k]=oldBank[i,k]
            else:
                bank[i,k]=[j.forward(q,draws[i],b,d,n=n,steps=n) for d in logD]
        print("CLOSURE",i,flush=True)
    model=JointInverse(logD,bank.reshape(-1,ng,len(j.SITES)),np.tile(w/nc,nc),np.tile(beta,nc),nr,nd)
    rows=[]
    for t in truths:
        y=t["observations"]
        p=model.posterior(list(enumerate(y[:5])))
        s=model.summaries(p,np.array(t["truth"]))
        pit,_=model.predictive(p,5,y[5])
        rows.append(dict(case=t["case"],mean=s["mean"],width=s["width90"],
                         bounds=s["bounds90"],pit=pit,accepted=screen_diffusivity(s["width90"][1],pit).accepted))
    result=dict(config=list(config),seed=SEED,truths=truths,rows=rows,
                truth_sha256=hashlib.sha256(Path(truth_path).read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                table_sha256=hashlib.sha256(archived.read_bytes()).hexdigest())
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,allow_nan=False)+"\n")


def freeze(output):
    source=ROOT/"results/high_schmidt/study.json"
    archived=ROOT/"results/joint_inverse/forward.npz"
    with np.load(archived,allow_pickle=False) as a:
        q,mu,oldD=[a[k] for k in ("q","mu","logD")]
    high=json.loads(source.read_text())
    draws=np.array(high["reference_draws"][:64])
    rng=np.random.default_rng(SEED)
    truths=[]
    for i in range(12):
        rho=float(rng.uniform(*j.LOG_RHO_W))
        d=float(rng.uniform(oldD[0],oldD[-1]))
        b=float(rng.normal(-.1,.1))
        g=draws[48+i] if i<8 else mu
        current=10**rho*np.exp(j.forward(q,g,b,d,i>=8,n=960,steps=960))
        y=current+np.hypot(1e-12,.05*current)*rng.standard_normal(len(current))
        truths.append(dict(case=i,truth=[rho,d],observations=y.tolist()))
    out=dict(seed=SEED,truths=truths,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             table_sha256=hashlib.sha256(archived.read_bytes()).hexdigest())
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,allow_nan=False)+"\n")


def aggregate(folder,output):
    data=[json.loads((Path(folder)/f"{i}.json").read_text()) for i in range(len(CONFIGS))]
    base=data[1]
    result=[]
    for config,a in zip(CONFIGS,data,strict=True):
        if a["config"]!=list(config) or a["truths"]!=base["truths"] or any(a[k]!=base[k] for k in ("seed","source_sha256","table_sha256","truth_sha256")):
            raise ValueError("unmatched experiment")
        if [r["case"] for r in a["rows"]]!=list(range(12)):
            raise ValueError("incomplete case records")
        delta=np.array([r["mean"] for r in a["rows"]])-np.array([r["mean"] for r in base["rows"]])
        width=np.array([r["width"] for r in a["rows"]])-np.array([r["width"] for r in base["rows"]])
        result.append(dict(config=list(config),max_mean_shift=np.max(abs(delta),axis=0).tolist(),
                           max_width_shift=np.max(abs(width),axis=0).tolist(),
                           max_pit_shift=max(abs(r["pit"]-b["pit"]) for r,b in zip(a["rows"],base["rows"])),
                           decision_flips=sum(r["accepted"]!=b["accepted"] for r,b in zip(a["rows"],base["rows"]))))
    Path(output).write_text(json.dumps(dict(baseline=list(BASE),results=result,
        scope="one-factor sensitivity relative to baseline; not a joint convergence guarantee"),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=int)
    p.add_argument("--folder")
    p.add_argument("--truth")
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if a.freeze: freeze(a.output)
    elif a.folder: aggregate(a.folder,a.output)
    else: run(a.index,a.output,a.truth)
