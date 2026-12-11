import numpy as np
import pytest
from chargeflow.scalar_closure import scalar_eddy_plus, scalar_nusselt
from chargeflow.transport import ChargeModel
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as OIL

@pytest.mark.parametrize('closure,power',[('nominal',4),('cubic',3),('scalar_cubic',3)])
def test_wall_scaling(closure,power):
    a=scalar_eddy_plus(np.array([1e-4,2e-4]),1000,closure)
    assert a[1]/a[0]==pytest.approx(2**power,rel=1e-4)
    assert scalar_eddy_plus(0,1000,closure)==0

@pytest.mark.parametrize('forcing',['UIH','CHF'])
def test_molecular_only_Pr_independence(forcing):
    assert scalar_nusselt(500,0.01,forcing,'molecular')==pytest.approx(scalar_nusselt(500,10,forcing,'molecular'),rel=1e-10)

@pytest.mark.parametrize('forcing',['UIH','CHF'])
def test_scalar_refinement(forcing):
    assert scalar_nusselt(1132,16,forcing,'scalar_cubic',n=4097)==pytest.approx(scalar_nusselt(1132,16,forcing,'scalar_cubic',n=8193),rel=1e-5)

@pytest.mark.parametrize('closure,power',[('nominal',2),('cubic',1)])
def test_original_charge_model_unchanged(closure,power):
    a=ChargeModel(OIL,.04,3,damping_power=power)
    b=ChargeModel(OIL,.04,3,scalar_closure=closure)
    np.testing.assert_array_equal(a.Kf,b.Kf)
    np.testing.assert_array_equal(a.fully_developed(),b.fully_developed())

def test_new_charge_closure_bounded():
    m=ChargeModel(OIL,.04,3,scalar_closure='scalar_cubic')
    _,q=m.march([.5,3,30])
    assert np.all(q>=0) and np.all(q<=1+1e-9)
    assert np.all(np.diff([m.current(x) for x in q])>0)
