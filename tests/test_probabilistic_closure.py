import numpy as np
import pytest
from chargeflow.probabilistic_closure import ClosureGP,coordinates
from chargeflow.scalar_closure import scalar_eddy_plus

def fit():
    y=np.geomspace(.2,100,24);x=coordinates(y,200,1,'UIH')
    return ClosureGP().fit(x,np.full(len(x),.15),np.repeat('a',len(x)))

def test_posterior_matches_direct_gaussian_conditioning():
    m=fit();q=coordinates([1,5,50],200,1,'UIH')
    k=m.kernel(m.x,m.x)+m.case_kernel(m.x,m.x,m.ids,m.ids)+m.nugget**2*np.eye(len(m.x))
    cross=m.kernel(m.x,q)
    a,c=m.predict(q,full=True)
    np.testing.assert_allclose(a,cross.T@np.linalg.solve(k,np.full(len(m.x),.15)),atol=1e-12)
    expected=m.kernel(q,q)-cross.T@np.linalg.solve(k,cross)+m.case_kernel(q,q,np.zeros(3),np.zeros(3))+m.nugget**2*np.eye(3)
    np.testing.assert_allclose(c,expected,atol=1e-12)
    np.testing.assert_allclose(m.predict(q)[1]**2,np.diag(c),atol=1e-12)
    assert np.linalg.eigvalsh(c).min()>0

def test_cubic_wall_and_axis_symmetry():
    m=fit();y=np.array([0.,1e-6,2e-6]);d,_=m.diffusivity(y,200,1,'UIH')
    assert d[0]==0 and d[2]/d[1]==pytest.approx(8,rel=1e-5)
    # Difference to axis scales quadratically in distance.
    a,_=m.diffusivity([199.98,199.99,200],200,1,'UIH')
    assert abs(a[0]-a[2])<1e-5*a[2]

def test_uncertainty_components_and_extrapolation_gate():
    m=fit();q=coordinates([1,10],200,1,'UIH')
    _,s=m.predict(q);_,latent=m.predict(q,False,False)
    np.testing.assert_allclose(s*s-latent*latent,m.case_amp**2+m.nugget**2)
    with pytest.raises(ValueError):m.diffusivity([1],200,3.93e6,'UIH')
    with pytest.raises(ValueError):m.diffusivity([1],200,1,'CHF')
    assert np.isfinite(m.diffusivity([1],200,3.93e6,'UIH',True)[0]).all()

def test_case_discrepancy_independent_between_cases():
    m=fit();x=m.x[:2]
    k=m.case_kernel(x,x,np.array(['a','b']),np.array(['a','b']))
    assert k[0,1]==0 and k[0,0]==pytest.approx(m.case_amp**2)

def test_invalid_coordinates_and_prior():
    with pytest.raises(ValueError):coordinates([-1],200,1,'UIH')
    with pytest.raises(ValueError):ClosureGP(nugget=0)


def test_archived_cross_validation_partitions_and_summaries():
    import csv, json, hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    s=json.loads((root/'results/probabilistic_closure/study.json').read_text())
    manifest={r['case']:r for r in csv.DictReader((root/'data/dns/profile_manifest.csv').open())}
    names=set(manifest)
    assert len(names)==s['case_count']==17 and len(s['rows'])==75
    assert set(s['source_hashes'])==names
    for n,h in s['source_hashes'].items():
        assert hashlib.sha256((root/'data/dns/profiles'/(n+'.dat')).read_bytes()).hexdigest()==h
    seen=set()
    groups={}
    for r in s['rows']:
        k=(r['prior'],r['fold'],r['case']);assert k not in seen;seen.add(k)
        n=r['case'];fold=r['fold'];training=r['training_cases']
        if fold.startswith('LOCO:'):
            held={fold.split(':',1)[1]};g=r['prior']
        elif fold=='block:Pr1':
            held={x for x,v in manifest.items() if float(v['Pr'])==1};g=fold
        else:
            held={x for x,v in manifest.items() if v['forcing']==fold.split(':',1)[1]};g=fold
        assert n in held and set(training)==names-held and len(training)==len(set(training))
        if not fold.startswith('LOCO:'):assert r['prior']=='baseline'
        groups.setdefault(g,[]).append(r)
    assert {k:len(v) for k,v in groups.items()}=={'baseline':17,'narrow':17,'wide':17,'block:UIH':11,'block:CHF':6,'block:Pr1':7}
    for g,rr in groups.items():
        for reg in ('radial','near_wall','log_weighted'):
            entries=[r['regions'][reg] for r in rr]
            for k,v in s['summary'][g][reg]['gp'].items():
                assert np.mean([e['gp'][k] for e in entries])==pytest.approx(v,rel=1e-10)
            for k,v in s['summary'][g][reg]['baselines'].items():
                assert np.mean([e['baselines'][k] for e in entries])==pytest.approx(v,rel=1e-10)
        assert np.mean([abs(r['Nu_error_pct']) for r in rr])==pytest.approx(s['summary'][g]['Nu_mean_abs_error_pct'])


def test_archived_heldout_curves_match_dns_and_scores():
    import json
    from pathlib import Path
    from chargeflow.dns_profiles import reconstruct
    root=Path(__file__).resolve().parents[1]
    s=json.loads((root/'results/probabilistic_closure/study.json').read_text())
    curves=json.loads((root/'results/probabilistic_closure/heldout_curves.json').read_text())
    rr=[r for r in s['rows'] if r['prior']=='baseline' and r['fold'].startswith('LOCO:')]
    assert len(rr)==len(curves)==17
    for r in rr:
        n=r['case'];c=curves[n];y=np.asarray(c['y']);truth=np.asarray(c['truth']);mu=np.asarray(c['mean']);sd=np.asarray(c['sd'])
        rp=r['Re_tau'];p=reconstruct(np.loadtxt(root/'data/dns/profiles'/(n+'.dat')),rp,r['Pr'],r['forcing'])
        mask=p['gradient_resolved']&(p['apparent']>0)&(p['gradient']>0)&(p['flux']>0)&(p['y_face']>=.2)&(p['y_face']<=.9*rp)
        np.testing.assert_array_equal(y,p['y_face'][mask]);np.testing.assert_allclose(truth,np.log10(p['apparent'][mask]),atol=1e-12)
        assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
        for reg,m in [('radial',y>=1),('near_wall',y<=2)]:
            e=mu[m]-truth[m];ss=sd[m];v=r['regions'][reg]['gp']
            assert np.sqrt(np.mean(e**2))==pytest.approx(v['rmse'])
            assert np.mean(abs(e)<=1.6448536269514722*ss)==pytest.approx(v['coverage90'])
            assert np.mean(-.5*(e/ss)**2-np.log(ss)-.5*np.log(2*np.pi))==pytest.approx(v['logscore'])
