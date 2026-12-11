"""Regenerate release figures from independently audited stored records."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/release/figures'

def main():
    audit=json.loads((OUT.parent/'audit.json').read_text()); OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    # Coverage intervals are pointwise Wilson intervals on independent truth cases.
    configs=[('v02',['matched','cubic_wall_truth'],['eig','fixed','random'],['Adaptive','Fixed','Random'],['Matched','Wrong closure']),('robust',['nominal','cubic_wall','sct_0p7'],['nominal_same_adaptive','joint_adaptive','bma_optimized_fixed'],['Single closure','Adaptive BMA','Optimized fixed BMA'],['Nominal','Cubic wall','Excluded Scₜ']),('discrepancy',['nominal','cubic_wall','sct_0p7','structured_bias','extra_scatter'],['bma_same_diagnostic','discrepancy_diagnostic'],['BMA','Discrepancy-aware'],['Nominal','Cubic wall','Excluded Scₜ','Structured bias','Extra scatter'])]
    for key,scenarios,arms,labels,names in configs:
        fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained'); x=np.arange(len(scenarios)); w=.7/len(arms)
        for i,(arm,label) in enumerate(zip(arms,labels)):
            vals=[audit[key]['metrics'][s][arm] for s in scenarios]; y=np.array([v['coverage90'][1] for v in vals]); ci=np.array([v['coverage_wilson95'][1] for v in vals]); ax.bar(x+(i-(len(arms)-1)/2)*w,y,w,label=label,yerr=np.maximum(0,np.array([y-ci[:,0],ci[:,1]-y])),capsize=3)
        ax.axhline(.9,ls='--',color='0.35',lw=1,label='Nominal 90%'); ax.set(ylim=(0,1.08),ylabel='Diffusivity interval coverage',xticks=x,xticklabels=names); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); fig.savefig(OUT/f'{key}_coverage.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained'); rows=audit['dns']['rows']; x=[r['Re_b'] for r in rows]; ax.loglog(x,[r['darcy_dns'] for r in rows],'o',label='Published DNS'); ax.loglog(x,[r['darcy_model'] for r in rows],'-s',label='Mixing-length model'); ax.loglog(x,[r['darcy_prandtl'] for r in rows],'--',label='Prandtl correlation'); ax.set(xlabel='Bulk Reynolds number',ylabel='Darcy friction factor'); ax.legend(frameon=False); fig.savefig(OUT/'dns_friction.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained'); metrics=audit['discrepancy']['metrics']; labels=['Nominal','Cubic wall','Excluded Scₜ','Structured bias','Extra scatter']
    vals=[metrics[s]['discrepancy_diagnostic']['holdout_logscore']-metrics[s]['bma_same_diagnostic']['holdout_logscore'] for s in ['nominal','cubic_wall','sct_0p7','structured_bias','extra_scatter']]; ax.barh(labels,vals); ax.axvline(0,color='0.4',lw=1); ax.set(xlabel='Change in held-out log score (nats)'); ax.invert_yaxis(); fig.savefig(OUT/'predictive_logscore.png'); plt.close(fig)
if __name__=='__main__': main()
