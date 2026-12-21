"""Independent channel current audit, retaining all discrepancies."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scripts.coupled_channel_study import H,TAU,TIMES,bank,continuum

def reference(D,t,n=4000):
    # Integrate the continuum steady solution minus its decaying sine modes.
    ell=np.sqrt(D*TAU)
    k=np.arange(1,n,2)*np.pi
    decay=D*(k/H)**2+1/TAU
    coeff=4*D*k/H**2/decay
    steady=quad(lambda z:6*z*(1-z)*np.cosh(H*(z-.5)/ell)/np.cosh(H/(2*ell)),0,1,epsabs=1e-13)[0]
    transient=quad(lambda z:6*z*(1-z)*np.dot(coeff*np.exp(-t*decay),np.sin(k*z)),0,1,epsabs=1e-13,limit=500)[0]
    return H*(steady-transient)

def run():
    ds=np.geomspace(1e-8,1e-6,33)
    truth=np.array([[reference(d,t) for t in TIMES] for d in ds])
    series=np.array([continuum(d) for d in ds])
    e=lambda x:float(np.max(abs(x-truth)/abs(truth)))
    rows=[]
    for n in (128,256,512,1024):
        pred,_=bank(n,ds)
        rows.append(dict(n=n,max_relative_error=e(pred),current=pred.tolist()))
    return dict(diffusivity=ds.tolist(),times=TIMES.tolist(),reference=truth.tolist(),series=series.tolist(),series_error=e(series),meshes=rows,passed=e(series)<=1e-5 and rows[-1]["max_relative_error"]<=.001)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=run();a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("FORWARD_AUDIT",result["series_error"],[(r["n"],r["max_relative_error"]) for r in result["meshes"]],result["passed"])
    if not result["passed"]:raise SystemExit(1)
