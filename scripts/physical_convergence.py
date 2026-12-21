"""Numerical qualification of the nominal pipe model, not experimental validation."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chargeflow.transport import ChargeModel
from chargeflow.transport_reference import RadialReference
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from chargeflow.hydro import dUdy_plus,nut_plus

LENGTHS=np.array([.05,.2,1.,4.])
CONFIGS=((240,240,1.),(480,240,1.),(240,960,1.),
         (480,960,1.),(960,1920,1.),(960,1920,.25),(1920,3840,.25))
VELOCITIES=(2.,4.,8.)
D_FACTORS=(.1,1.,10.)


def reference(fluid,R,U,n):
    model=ChargeModel(fluid,R,U,n=480)
    ut=model.flow.u_tau; Rp=model.flow.Rp
    y=np.r_[0.,np.geomspace(1e-10,Rp,60000)]
    up=cumulative_trapezoid(dUdy_plus(y,Rp),y,initial=0.)
    velocity=lambda x:ut*np.interp((R-x)*ut/fluid.nu,y,up)
    diffusivity=lambda x:fluid.D+fluid.nu*nut_plus((R-x)*ut/fluid.nu,Rp)
    r=np.unique(np.r_[0.,R-np.geomspace(min(R*1e-9,fluid.debye*1e-4),R,n-1),R])
    ref=RadialReference(r,velocity,diffusivity,fluid.tau)
    attempts=[]
    solutions={}
    for method in ("BDF","Radau","spectral"):
        try:
            c=ref.march(LENGTHS,method=method)
            if not np.isfinite(c).all() or c.min() < -1e-7 or c.max() > 1+1e-7:
                raise RuntimeError("nonfinite or unbounded reference profile")
            solutions[method]=[ref.current(a) for a in c]
            attempts.append(dict(method=method,success=True))
        except (RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            attempts.append(dict(method=method,success=False,error=str(exc)))
    if not solutions:
        raise RuntimeError(json.dumps(attempts))
    method=next(m for m in ("BDF","Radau","spectral") if m in solutions)
    cross_error=max(relative(a,b) for i,a in enumerate(solutions.values()) for j,b in enumerate(solutions.values()) if i!=j) if len(solutions)>1 else None
    steady=ref.steady()
    return dict(current=solutions[method],method=method,attempts=attempts,
                integrator_currents=solutions,integrator_relative_error=cross_error,
                steady_current=ref.current(steady),
                steady_flux=ref.balance(steady)["wall_input"]/R,
                balance=ref.balance(steady))


def relative(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))/np.maximum(np.abs(b),1e-30)))


def run(output):
    rows=[]
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    def checkpoint():
        result=dict(scope="nominal shared constitutive model; numerical cross-verification only",
                    lengths=LENGTHS.tolist(),rows=rows,
                    finest_configuration_passed=len(rows)==len(VELOCITIES)*len(D_FACTORS) and
                    all(a.get("configs",[]) and a["configs"][-1]["passed"] for a in rows))
        tmp=output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(output)
        return result
    for U in VELOCITIES:
        for factor in D_FACTORS:
            try:
                fluid=OIL.with_D(OIL.D*factor);R=.04
                coarse=reference(fluid,R,U,960)
                fine=reference(fluid,R,U,1920)
                finer=reference(fluid,R,U,3840)
                ref_error={k:relative(fine[k],finer[k]) for k in ("current","steady_current","steady_flux")}
                ref_ok=all(v<=.001 for v in ref_error.values())
                cross=[a["integrator_relative_error"] for a in (coarse,fine,finer) if a["integrator_relative_error"] is not None]
                # Require successful BDF/Radau overlap at least once per condition.
                integrator_ok=bool(cross) and all(v<=.001 for v in cross)
                ref_ok=ref_ok and integrator_ok
                configs=[]
                for n,steps,wall_factor in CONFIGS:
                    model=ChargeModel(fluid,R,U,n=n)
                    if wall_factor!=1.:
                        model=ChargeModel(fluid,R,U,n=n,y1p=model.yp[1]*wall_factor)
                    _,profiles=model.march(LENGTHS,steps=steps)
                    steady=model.fully_developed()
                    current=[model.current(a) for a in profiles]
                    steady_current=model.current(steady)
                    flux=model.wall_flux(steady)
                    errors=dict(current=relative(current,finer["current"]),
                                steady_current=relative(steady_current,finer["steady_current"]),
                                steady_flux=relative(flux,finer["steady_flux"]))
                    configs.append(dict(n=n,steps=steps,wall_factor=wall_factor,
                                        first_wall_node_m=float(model.yp[1]*fluid.nu/model.flow.u_tau),
                                        current=current,steady_current=steady_current,steady_flux=flux,
                                        errors=errors,passed=ref_ok and errors["current"]<=.005 and
                                        errors["steady_current"]<=.005 and errors["steady_flux"]<=.01))
                rows.append(dict(U=U,D=fluid.D,reference=[coarse,fine,finer],
                                 reference_error=ref_error,reference_qualified=ref_ok,integrator_qualified=integrator_ok,configs=configs))
                print("CASE",U,factor,configs[-1]["errors"],flush=True)
            except (RuntimeError,FloatingPointError,np.linalg.LinAlgError,ValueError) as exc:
                rows.append(dict(U=U,D=OIL.D*factor,error=str(exc),configs=[]))
                print("FAILED_CASE",U,factor,str(exc),flush=True)
            checkpoint()
    return checkpoint()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    result=run(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("GATE",result["finest_configuration_passed"])
