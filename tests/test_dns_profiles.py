import numpy as np
import pytest
from chargeflow.dns_profiles import reconstruct,metrics

def manufactured(Rp=100., Pr=2., n=1000):
    # Staggered grid; flux split with prescribed positive alpha_t+ = y^3/1e4.
    edges=np.linspace(0,Rp,n+2); yf=edges[1:-1]; yc=(edges[:-2]+yf)/2
    a=np.zeros((n,18));a[:,0]=yf;a[:,1]=yc
    a[:,4]=yc*(1-yc/(2*Rp));a[:,10]=yc*(1-yc/(2*Rp))
    r=1-yf/Rp;d=yf**3/1e4;g=r/(1/Pr+d)
    a[:,13]=d*g;a[:,14]=-g/Pr
    a[:,8]=r*.5;a[:,9]=-r*.5
    return a,d

def test_staggered_ratio_and_flux_balance():
    a,d=manufactured();p=reconstruct(a,100,2,'UIH')
    resolved=p['gradient_resolved']
    np.testing.assert_allclose(p['apparent'][resolved],d[resolved])
    assert np.isnan(p['apparent'][~resolved]).all()
    assert (~resolved).sum()>1
    assert np.isnan(p['apparent'][0])
    np.testing.assert_allclose(p['heat_residual'],0,atol=1e-14)
    np.testing.assert_allclose(p['momentum_residual'],0,atol=1e-14)
    assert metrics(p)['near_wall_slope']==pytest.approx(3)

def test_signed_and_unresolved_are_not_clipped():
    a,_=manufactured();a[50,14]=.01;a[51,14]=0
    p=reconstruct(a,100,2,'UIH')
    assert p['apparent'][50]<0 and not p['valid'][50]
    assert np.isnan(p['apparent'][51]) and not p['valid'][51]
    assert metrics(p)['countergradient']==1

def test_invalid_layout_rejected():
    a,_=manufactured()
    with pytest.raises(ValueError):reconstruct(a[::-1],100,2,'UIH')
    with pytest.raises(ValueError):reconstruct(a[:,:17],100,2,'UIH')

def test_source_rows_wall_normalization():
    # Selected published UIH Re_tau 1131.82 Pr=1 rows; values from cols
    # 1,2,5,9,10,11,14,15. CC BY 4.0, see data/dns/README_profiles.md.
    v=np.array([[.05003740353,.02501875836,.02503632396,1.332741699e-7,-1.000669015,.02503669788,1.631206543e-8,-1.],
                [.1066135847,.07832555068,.07837877934,1.289137750e-6,-1.000616708,.07837994747,5.005207284e-7,-1.000657681],
                [.1791927482,.1429031664,.1429962206,6.186478052e-6,-1.000544607,.1429983407,3.039745701e-6,-1.000595329],
                [.2789329879,.2290628681,.2292028455,2.351961452e-5,-1.000435526,.2292062237,1.251917700e-5,-1.000504936]])
    a=np.zeros((len(v),18));a[:,[0,1,4,8,9,10,13,14]]=v
    p=reconstruct(a,1131.82,1,'UIH')
    assert p['apparent'][1]==pytest.approx(5.005207284e-7/1.000657681)
    assert metrics(p)['heat_flux_max_abs']<.002
    # This excerpt tests parsing/normalization only, not full-profile integrals.


def test_archived_profiles_and_summary_reproduce():
    import csv, hashlib, json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    manifest=list(csv.DictReader((root/'data/dns/profile_manifest.csv').open()))
    summary=json.loads((root/'results/dns_profiles/summary.json').read_text())
    assert len(manifest)==summary['case_count']==17
    assert {r['case'] for r in manifest}=={r['case'] for r in summary['cases']}
    counts=np.zeros(4,dtype=int)
    for r in summary['cases']:
        raw=root/'data/dns/profiles'/(r['case']+'.dat')
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==r['sha256']
        p=reconstruct(np.loadtxt(raw),float(r['Re_tau']),float(r['Pr']),r['forcing'])
        m=metrics(p)
        for k in ('rows','scored','countergradient','unresolved','near_wall_n'):
            assert m[k]==r[k]
        for k in ('Nu_integral','Re_b_integral','near_wall_slope','heat_flux_max_abs','momentum_max_abs'):
            assert m[k]==pytest.approx(r[k],rel=1e-8,abs=1e-10)
        for c in m['log10_rmse']:
            assert m['log10_rmse'][c]==pytest.approx(r['log10_rmse'][c],rel=1e-8,abs=1e-10)
        counts+=np.array([m[k] for k in ('rows','scored','countergradient','unresolved')])
    np.testing.assert_array_equal(counts,[summary[k] for k in ('rows','scored','countergradient','unresolved')])
