import numpy as np
import pytest
from scipy.integrate import quad
from chargeflow.high_schmidt import cubic_layer,TransferredClosure,sample_reference
from chargeflow.probabilistic_closure import ClosureGP,coordinates
from chargeflow.scalar_closure import scalar_eddy_plus
from chargeflow.transport import ChargeModel
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL

def test_cubic_asymptote_resistance():
    for sc in [16,1e4,4e6]:
        a=.001;d,r=cubic_layer(sc,a)
        assert a*d**3==pytest.approx(1/sc)
        integral=quad(lambda x:1/(1+x**3),0,np.inf)[0]*sc*d
        assert integral==pytest.approx(r)
    assert cubic_layer(8e6,.001)[0]/cubic_layer(1e6,.001)[0]==pytest.approx(.5)

def test_transfer_wall_scaling_and_guard():
    q=np.linspace(0,3,32);f=TransferredClosure(q,np.full(32,.1),OIL.Sc,16,-.1)
    y=np.array([0,1e-7,2e-7]);d=f(y,400)
    assert d[0]==0 and d[2]/d[1]==pytest.approx(8,rel=1e-5)
    assert d[1]/y[1]**3==pytest.approx(f.a,rel=1e-5)
    assert f(f.crossover(OIL.Sc,400),400)==pytest.approx(1/OIL.Sc)
    with pytest.raises(ValueError):f([5000],6000)

def test_optional_face_callable_matches_builtin():
    a=ChargeModel(OIL,.04,3,scalar_closure='scalar_cubic')
    b=ChargeModel(OIL,.04,3,eddy_function=lambda y,r:scalar_eddy_plus(y,r,'scalar_cubic'))
    np.testing.assert_array_equal(a.Kf,b.Kf)
    np.testing.assert_array_equal(a.fully_developed(),b.fully_developed())
    with pytest.raises(ValueError):ChargeModel(OIL,.04,3,eddy_function=lambda y,r:-np.ones_like(y))
    with pytest.raises(ValueError):ChargeModel(OIL,.04,3,scalar_closure='nominal',eddy_function=lambda y,r:y)

def test_joint_draws_reproducible_and_coherent():
    y=np.geomspace(.2,100,24);x=coordinates(y,200,16,'UIH')
    m=ClosureGP().fit(x,np.full(len(x),.15),np.repeat('a',len(x)))
    q,mu,a=sample_reference(m,200,16,'UIH',256,7,32)
    _,_,b=sample_reference(m,200,16,'UIH',256,7,32)
    np.testing.assert_array_equal(a,b)
    assert np.corrcoef(a[:,0],a[:,1])[0,1]>.8
    assert a.shape==(256,32)


def test_archived_transfer_study_integrity_and_replay():
    import hashlib,json
    from pathlib import Path
    from scripts.high_schmidt_study import simulate
    root=Path(__file__).resolve().parents[1]
    s=json.loads((root/'results/high_schmidt/study.json').read_text())
    assert s['draws_per_scenario']==64 and len(s['rows'])==256
    for n,h in s['source_hashes'].items():
        assert hashlib.sha256((root/'data/dns/profiles'/(n+'.dat')).read_bytes()).hexdigest()==h
    assert len(s['source_hashes'])==17
    q=np.asarray(s['reference_q']);draws=np.asarray(s['reference_draws']);assert draws.shape==(64,len(q))
    assert s['oil']['Sc']==pytest.approx(OIL.Sc)
    pr=s['reference']['Pr'];rp=s['target_Re_tau']
    assert set(s['summary'])=={'frozen','suppressed','amplified','uncertain'}
    for name in s['summary']:
        rows=[r for r in s['rows'] if r['scenario']==name]
        assert sorted(r['draw'] for r in rows)==list(range(64))
        assert np.asarray([r['current'] for r in rows]).shape==(64,3,4)
        for r in rows:
            f=TransferredClosure(q,draws[r['draw']],OIL.Sc,pr,r['beta'])
            delta,resistance=cubic_layer(OIL.Sc,f.a)
            assert r['a']==pytest.approx(f.a,rel=1e-10)
            assert r['crossover_asymptotic']==pytest.approx(delta,rel=1e-10)
            assert r['planar_resistance']==pytest.approx(resistance,rel=1e-10)
            for a,b in zip(r['crossover'],rp):
                assert f(a,b)==pytest.approx(1/OIL.Sc,rel=1e-7,abs=1e-16)
            assert np.isfinite(r['current']).all() and (np.asarray(r['current'])>0).all()
        for key in ('current','crossover','crossover_asymptotic','a','planar_resistance'):
            np.testing.assert_allclose(np.quantile([r[key] for r in rows],[.05,.5,.95],axis=0),s['summary'][name][key],rtol=1e-9,atol=1e-14)
        r=next(r for r in rows if r['draw']==15)
        f=TransferredClosure(q,draws[15],OIL.Sc,pr,r['beta'])
        current,_,_=simulate(f)
        np.testing.assert_allclose(current,r['current'],rtol=2e-6,atol=1e-15)
    jac=np.asarray(s['local_sensitivity']['jacobian']);assert jac.shape==(12,3)
    np.testing.assert_allclose(jac[:,0],1)
    sv=np.linalg.svd(jac,compute_uv=False)
    np.testing.assert_allclose(sv,s['local_sensitivity']['singular_values'],rtol=1e-9)
    assert sv[0]/sv[-1]==pytest.approx(s['local_sensitivity']['condition_number'])
    assert len(s['refinement'])==16
    assert max(r['max_rel'] for r in s['refinement'])<.002
