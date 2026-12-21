import numpy as np
import pytest
from scipy.linalg import expm
from chargeflow.transport_reference import RadialReference


@pytest.mark.parametrize("graded",[False,True])
def test_modal_exponential(graded):
    r=np.r_[0.,1-np.geomspace(1,1e-4,63)[1:],1.] if graded else np.linspace(0,1,65)
    ref=RadialReference(r,lambda x:1.2-.8*x*x,lambda x:.1+.2*x*x,2.)
    lengths=np.array([.001,.03,.3,2.])
    c=ref.march(lengths,method="spectral")
    steady=ref.steady()[:-1]
    expected=np.array([steady-expm(ref.L.toarray()*t)@steady for t in lengths])
    np.testing.assert_allclose(c[:,:-1],expected,atol=2e-7,rtol=2e-6)
    for method in ("BDF","Radau"):
        np.testing.assert_allclose(c,ref.march(lengths,method=method),atol=2e-7,rtol=2e-6)
    assert c.min()>=-1e-8 and c.max()<=1+1e-8
    assert np.min(np.diff(c,axis=0))>=-1e-8
