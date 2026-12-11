"""Stagger-aware reconstruction from Sapienza pipe_prandtl stats_inn.dat.

Face flux and gradient use columns 1, 14 and 15 (one-based); centre
velocity/temperature use 2, 5 and 11. Never divide by the centre gradient
or silently clip a signed apparent diffusivity.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from .scalar_closure import scalar_eddy_plus

CLOSURES = ('nominal', 'cubic', 'scalar_cubic')


def reconstruct(a, Rp, Pr, forcing, gradient_floor=1e-4):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 18 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError('expected finite 18-column stats_inn table')
    if not np.isfinite([Rp, Pr, gradient_floor]).all() or min(Rp, Pr, gradient_floor) <= 0:
        raise ValueError('positive Re_tau, Pr and gradient floor required')
    yf, yc, u, theta, stress, visc, turbulent, molecular = a[:, [0,1,4,10,8,9,13,14]].T
    if not (np.all(np.diff(yf)>0) and np.all(np.diff(yc)>0)
            and np.all((0<yc)&(yc<yf)&(yf<Rp))
            and np.all(yc[1:]>yf[:-1])):
        raise ValueError('invalid staggered wall coordinates')
    g = -Pr*molecular   # dTheta+/dy+
    grad_ok = np.abs(g) >= gradient_floor*Pr
    # The first molecular-flux row is prescribed by the source, not a local derivative.
    grad_ok[0] = False
    apparent = np.divide(turbulent,g,out=np.full_like(g,np.nan),where=grad_ok)
    nu_t = np.divide(stress,-visc,out=np.full_like(g,np.nan),where=np.abs(visc)>=gradient_floor)
    nu_t[0] = np.nan
    radius = 1-yf/Rp
    # Endpoints for centre quadrature: no-slip/no temperature offset at wall,
    # nearest centre value at axis (small omitted annulus).
    x = np.r_[0.,yc,Rp]; U = np.r_[0.,u,u[-1]]; T=np.r_[0.,theta,theta[-1]]
    w = U*(1-x/Rp)
    integral = np.trapezoid(w,x)
    if integral <= 0 or np.trapezoid(w*T,x)<=0:
        raise ValueError('invalid mixed-mean velocity/temperature')
    bulk = 2*integral/Rp
    nu = 2*Rp*Pr/(np.trapezoid(w*T,x)/integral)
    if forcing == 'UIH':
        expected = radius
    elif forcing == 'CHF':
        tail = -cumulative_trapezoid(w[::-1],x[::-1],initial=0)[::-1]
        expected = np.interp(yf,x,tail)/(radius*integral)
    else:
        raise ValueError('only UIH and CHF supported')
    heat_residual = turbulent-molecular-expected
    momentum_residual = stress-visc-radius
    # Predeclared score region: outside first face, away from tiny gradients
    # and axis, positive downgradient flux. Excluded points remain in output.
    valid = grad_ok & (apparent>0) & (g>0) & (turbulent>0) & (yf>=1) & (radius>=.1)
    pred = {c:scalar_eddy_plus(yf,Rp,c) for c in CLOSURES}
    return dict(y_face=yf,y_center=yc,U=u,Theta=theta,gradient=g,flux=turbulent,
                apparent=apparent,nu_t=nu_t,valid=valid,gradient_resolved=grad_ok,
                heat_residual=heat_residual,momentum_residual=momentum_residual,
                expected_flux=expected,total_flux=turbulent-molecular,pred=pred,
                Nu_integral=float(nu),Re_b_integral=float(2*Rp*bulk))


def metrics(p):
    y=p['y_face']; valid=p['valid']; a=p['apparent']
    # Pointwise scores are descriptive, not independent samples.
    errors = {c:float(np.sqrt(np.mean(np.log10(v[valid]/a[valid])**2)))
              for c,v in p['pred'].items()} if valid.any() else {}
    # Fit slope only in the predeclared near-wall region; no statistical CI.
    near = p['gradient_resolved'] & (a>0) & (p['gradient']>0) & (y>=.2)&(y<=2.)
    slope = float(np.polyfit(np.log(y[near]),np.log(a[near]),1)[0]) if near.sum()>=4 else None
    return dict(rows=len(y),scored=int(valid.sum()),
                unresolved=int((~p['gradient_resolved']).sum()),
                countergradient=int(np.sum(p['gradient_resolved'] & (a<0))),
                nonpositive_gradient=int(np.sum(p['gradient_resolved'] & (p['gradient']<=0))),
                heat_flux_max_abs=float(np.max(np.abs(p['heat_residual'][1:]))),
                momentum_max_abs=float(np.max(np.abs(p['momentum_residual'][1:]))),
                log10_rmse=errors,near_wall_n=int(near.sum()),near_wall_slope=slope,
                Nu_integral=p['Nu_integral'],Re_b_integral=p['Re_b_integral'])
