"""Case-level selective inference metrics with explicit acquisition cost."""
import math


def selective_metrics(truth, estimate, accepted, measurements):
    rows=list(zip(truth,estimate,accepted,measurements,strict=True))
    if not rows:
        raise ValueError("empty evaluation")
    for t,e,a,c in rows:
        if not math.isfinite(t) or not math.isfinite(e):
            raise ValueError("nonfinite log10 diffusivity")
        if not isinstance(a,bool) or not isinstance(c,int) or c<1:
            raise ValueError("invalid decision or measurement count")
    errors=[(e-t)**2 for t,e,a,c in rows]
    selected=[(e-t)**2 for t,e,a,c in rows if a]
    n=len(rows)
    return dict(n=n,accepted=len(selected),coverage=len(selected)/n,
                unconditional_rmse=math.sqrt(sum(errors)/n),
                conditional_rmse=math.sqrt(sum(selected)/len(selected)) if selected else None,
                total_measurements=sum(c for t,e,a,c in rows),
                mean_measurements=sum(c for t,e,a,c in rows)/n)


def risk_coverage(truth, estimate, uncertainty, measurements, thresholds):
    """Evaluate predeclared thresholds; lower uncertainty is preferred."""
    t,e,u,c=map(list,(truth,estimate,uncertainty,measurements))
    if not len(t)==len(e)==len(u)==len(c):
        raise ValueError("unequal case counts")
    if any(not math.isfinite(x) or x<0 for x in u):
        raise ValueError("invalid uncertainty")
    out=[]
    for threshold in thresholds:
        if not math.isfinite(threshold) or threshold<0:
            raise ValueError("invalid threshold")
        out.append(dict(threshold=threshold,**selective_metrics(t,e,[x<=threshold for x in u],c)))
    return out
