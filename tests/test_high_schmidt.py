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
