"""Manual screenshot-coordinate readings, not original authors' numerical data."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from chargeflow.cabaleiro import fixed_wall,core_model,eddy_closure

# Screenshot 792x1224; axes calibrated from labelled ticks. Read selected
# curve centres by eye, deliberately omit obscured points and wall overlap.
# +/- 4 px vertical reading tolerance and +/- 2 px horizontal tolerance;
# conservative envelope combines these, not a statistical confidence interval.
READS=[('fig5','rest',399.,600.5,194.,26.4,[(399,509),(447.5,503),(496,481),(544.5,438),(573.6,375)]),
       ('fig5','core',399.,600.5,194.,26.4,[(399,478),(447.5,478),(496,478),(525,478)]),
       ('fig10','rest',396.,498.5,208.,28.25,[(396,400),(448,393),(500,372),(552,323),(583.2,258)]),
       ('fig10','eddy',396.,498.5,208.,28.25,[(396,378),(448,373),(500,355),(552,315),(583.2,257)])]

def run():
    rest=fixed_wall(); a,c,core=core_model(rest);dt,_=eddy_closure();eddy=fixed_wall(dt)
    funcs={'rest':rest,'core':core,'eddy':eddy}; rows=[];summary={}
    for fig,name,x0,y0,xscale,yscale,points in READS:
        f=funcs[name]; group=[]
        for x,y in points:
            r=(x-x0)/xscale;q=(y0-y)/yscale;pred=float(f(r));
            eps=max(abs(float(f(max(0,r-2/xscale)))-pred),abs(float(f(min(1,r+2/xscale)))-pred))+4/yscale
            group.append(dict(x_px=x,y_px=y,r=r,read=q,pred=pred,error=pred-q,reading_envelope=eps,within_envelope=abs(pred-q)<=eps))
        rows.append(dict(figure=fig,curve=name,axis=[x0,y0,xscale,yscale],points=group))
        summary[fig+'_'+name]=dict(n=len(group),rmse=float(np.sqrt(np.mean([p['error']**2 for p in group]))),within=sum(p['within_envelope'] for p in group))
    return dict(status='manual approximate theoretical curve comparison; no G2 pass',source='https://electrostatics.org/wp-content/uploads/2023/08/2018_E4_v2.pdf',summary=summary,rows=rows)
if __name__=='__main__':
    p=ROOT/'results/benchmark/source_profile_reads.json';p.write_text(json.dumps(run(),indent=2)+'\n');print(p.read_text())
