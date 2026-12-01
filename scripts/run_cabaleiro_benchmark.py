"""Reproduce partial ESA 2018 theoretical benchmark; no fit to figure values."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import quad
from chargeflow.cabaleiro import fixed_wall,core_model,eddy_closure,solution,friction_re
from chargeflow.hydro import velocity_plus


def run():
    dt,meta=eddy_closure()
    q=fixed_wall(); a,c,p=core_model(q); t=fixed_wall(dt)
    rs=np.array([0.,.25,.5,.75,.9,1.])
    # Approximate reads from rendered conference figures, not raw numerical data.
    visual={'figure5_core_radius':.74,'figure5_core_charge':4.65,'figure10_center_charge':4.25}
    convergence=[]
    for h in [.1,.05,.025,.0125,.00625]:
        qh=fixed_wall(max_step=h); ah,ch,_=core_model(qh); th=fixed_wall(dt,max_step=h)
        convergence.append(dict(max_step=h,rest_center=float(qh(0)),core_radius=ah,core_charge=ch,eddy_center=float(th(0))))
    rt=friction_re(); y=np.linspace(0,rt,20001); u=velocity_plus(y,rt)
    def vel(r):return np.interp(rt*(1-r),y,u)
    lam=quad(lambda r:r*(1-r*r)*q(r),0,1)[0]/.25
    den=quad(lambda r:r*vel(r),0,1)[0]
    currents={name:quad(lambda r:r*vel(r)*fn(r),0,1,points=[a],epsabs=1e-7)[0]/den/lam for name,fn in [('core',p),('eddy',t)]}
    area=lambda fn:2*quad(lambda r:r*fn(r),0,1,points=[a],epsabs=1e-9)[0]
    return dict(status='PARTIAL theoretical benchmark; no experimental validation',source='https://electrostatics.org/wp-content/uploads/2023/08/2018_E4_v2.pdf',closure=meta,rest_wall_given_center_3p5=float(solution(3.5)(1)),rest_center=float(q(0)),core_radius=a,core_charge=c,eddy_center=float(t(0)),visual_estimates=visual,area_mean_rest=area(q),area_mean_core=area(p),area_mean_eddy=area(t),profile=dict(r=rs.tolist(),rest=q(rs).tolist(),core=p(rs).tolist(),eddy=t(rs).tolist()),step_convergence=convergence,transport_ratio_alternative_velocity=currents)

if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'results/benchmark/cabaleiro.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(run(),indent=2)+'\n');print(out)
