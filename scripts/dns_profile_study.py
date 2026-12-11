"""Fetch public DNS profile files, audit and reconstruct signed diffusivity.

No network calls for the default offline replay. Use --fetch for acquisition.
"""
import argparse,csv,hashlib,io,json,sys,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.dns_profiles import reconstruct,metrics,CLOSURES
BASE='https://newton.dma.uniroma1.it/pipe_prandtl/'
RAW=ROOT/'data/dns/profiles'; OUT=ROOT/'results/dns_profiles'

def run(fetch=False):
    RAW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    records=[]; profiles={}
    for row in csv.DictReader((ROOT/'data/dns/profile_manifest.csv').open()):
        case=row['case'];url=BASE+row['source_folder']+'stats_inn.dat';path=RAW/(case+'.dat')
        if fetch and not path.exists():
            req=urllib.request.Request(url,headers={'User-Agent':'ChargeFlowBayes research profile acquisition'})
            with urllib.request.urlopen(req,timeout=45) as r: payload=r.read(2_000_001)
            if len(payload)>2_000_000:raise ValueError('unexpected source size')
            # Parse before writing: no HTML or placeholder data.
            a=np.loadtxt(io.BytesIO(payload))
            reconstruct(a,float(row['Re_tau']),float(row['Pr']),row['forcing'])
            path.write_bytes(payload)
        payload=path.read_bytes(); a=np.loadtxt(io.BytesIO(payload))
        p=reconstruct(a,float(row['Re_tau']),float(row['Pr']),row['forcing']);m=metrics(p)
        records.append(dict(row,source_url=url,sha256=hashlib.sha256(payload).hexdigest(),
                            Nu_relative_error_pct=100*(m['Nu_integral']/float(row['Nu'])-1),
                            Re_b_relative_error_pct=100*(m['Re_b_integral']/float(row['Re_b'])-1),**m))
        profiles[case]=p
        cols=['y_face','y_center','U','Theta','gradient','flux','apparent','nu_t','gradient_resolved','valid','heat_residual','momentum_residual']
        np.savetxt(OUT/(case+'.csv'),np.column_stack([p[k] for k in cols]+[p['pred'][c] for c in CLOSURES]),
                   delimiter=',',header=','.join(cols+list(CLOSURES)),comments='',fmt='%.10e')
        print(case, m, flush=True)
    groups={}
    for name in ('UIH','CHF'):
        rows=[r for r in records if r['forcing']==name]
        groups[name]={c:float(np.mean([r['log10_rmse'][c] for r in rows])) for c in CLOSURES}
    summary=dict(scope='published thermal scalar DNS; signed apparent diffusivity, no charge validation',
                 case_count=len(records),rows=sum(r['rows'] for r in records),scored=sum(r['scored'] for r in records),
                 countergradient=sum(r['countergradient'] for r in records),unresolved=sum(r['unresolved'] for r in records),
                 mean_case_log10_rmse=groups,cases=records)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for axis,case in zip(ax,['UIH1','CHF180']):
        p=profiles[case];good=p['gradient_resolved'] & (p['apparent']>0)
        axis.loglog(p['y_face'][good],p['apparent'][good],'.',label='DNS apparent diffusivity')
        for c in CLOSURES:axis.loglog(p['y_face'],p['pred'][c],label=c)
        axis.set(xlabel='Wall distance y+',ylabel='Turbulent diffusivity / nu',title=case);axis.legend(fontsize=8)
    fig.savefig(OUT/'radial_closures.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    ui=[r for r in records if r['forcing']=='UIH']
    for c in CLOSURES:ax.semilogx([float(r['Pr']) for r in ui],[r['log10_rmse'][c] for r in ui],'-o',label=c)
    ax.set(xlabel='Prandtl number',ylabel='Pointwise log10 RMSE',title='UIH radial closure error (not independent point samples)');ax.legend()
    fig.savefig(OUT/'closure_error.png',dpi=180);plt.close(fig)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--fetch',action='store_true');args=ap.parse_args()
    s=run(args.fetch);print('DNS_PROFILE_SUMMARY '+json.dumps({k:v for k,v in s.items() if k!='cases'}))
