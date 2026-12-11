"""Reproduce external scalar benchmark and charge-transfer sensitivity (not validation)."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chargeflow.scalar_closure import scalar_nusselt, scalar_eddy_plus
from chargeflow.transport import ChargeModel
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL
from scipy.optimize import brentq

CLOSURES = ('nominal','cubic','scalar_cubic')

def run():
    rows = []
    with (ROOT/'data/dns/pipe_scalar_nusselt.csv').open() as f:
        for row in csv.DictReader(f):
            Rp, Pr, nu = [float(row[k]) for k in ('Re_tau','Pr','Nu')]
            pred = {c:scalar_nusselt(Rp,Pr,row['forcing'],c) for c in CLOSURES}
            fine = {c:scalar_nusselt(Rp,Pr,row['forcing'],c,n=16385) for c in CLOSURES}
            rows.append(dict(row, predictions=pred, error_pct={c:100*(p/nu-1) for c,p in pred.items()},
                             max_refine_rel=max(abs(fine[c]/p-1) for c,p in pred.items())))
    groups = {'UIH_all':[r for r in rows if r['forcing']=='UIH'],
              'UIH_Pr_ge_0.25':[r for r in rows if r['forcing']=='UIH' and float(r['Pr'])>=.25],
              'CHF_Pr1':[r for r in rows if r['forcing']=='CHF']}
    summary = {k:{c:float(np.mean([abs(r['error_pct'][c]) for r in g])) for c in CLOSURES} for k,g in groups.items()}
    charge = []
    for U in (1.5,3.,6.):
        for c in CLOSURES:
            vals = []
            for n,steps in ((400,400),(800,800)):
                m = ChargeModel(OIL,.04,U,n=n,scalar_closure=c)
                L,q = m.march([.5,3.,12.,30.],steps=steps)
                vals.append([float(m.current(a)) for a in q])
            root = brentq(lambda y:scalar_eddy_plus(y,m.flow.Rp,c)-1/OIL.Sc,0,m.flow.Rp/2)
            charge.append(dict(U=U,closure=c,Re=m.flow.Re,Sc=OIL.Sc,crossover_y_plus=root,
                               lengths_m=L.tolist(),current_per_wall_charge=vals[1],
                               max_refine_rel=float(np.max(np.abs(np.array(vals[0])/vals[1]-1)))))
    return dict(rows=rows,mean_abs_error_pct=summary,charge_sensitivity=charge,
                max_scalar_refine_rel=max(r['max_refine_rel'] for r in rows))

if __name__=='__main__':
    out=run(); dest=ROOT/'results/scalar_closure'; dest.mkdir(parents=True,exist_ok=True)
    (dest/'study.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['mean_abs_error_pct'],indent=2)); print('scalar refinement',out['max_scalar_refine_rel'])
    for r in out['charge_sensitivity']:
        print(r['U'],r['closure'],r['crossover_y_plus'],r['current_per_wall_charge'][-1],r['max_refine_rel'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    u=[r for r in out['rows'] if r['forcing']=='UIH']
    x=[float(r['Pr']) for r in u]
    ax.loglog(x,[float(r['Nu']) for r in u],'ko',label='Published DNS')
    for c in CLOSURES: ax.loglog(x,[r['predictions'][c] for r in u],label=c)
    ax.set(xlabel='Prandtl number',ylabel='Nusselt number',title='Uniform internal heating, Reτ ≈ 1140'); ax.legend(); fig.tight_layout(); fig.savefig(dest/'nusselt.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for r in out['charge_sensitivity']:
        if r['U']==3.: ax.loglog(r['lengths_m'],r['current_per_wall_charge'],marker='o',label=r['closure'])
    ax.set(xlabel='Pipe length (m)',ylabel='Current per wall charge (m³/s)',title='Oil, U = 3 m/s: exploratory closure sensitivity'); ax.legend(); fig.tight_layout(); fig.savefig(dest/'charge_sensitivity.png',dpi=180); plt.close(fig)
