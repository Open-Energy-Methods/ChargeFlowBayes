import pytest
from chargeflow.selective import selective_metrics,risk_coverage


def test_cost_and_risk():
    r=selective_metrics([0.,0.],[1.,2.],[True,False],[5,6])
    assert r["coverage"]==.5
    assert r["conditional_rmse"]==1.
    assert r["unconditional_rmse"]==pytest.approx(2.5**.5)
    assert r["total_measurements"]==11
    assert r["mean_measurements"]==5.5


def test_complete_abstention():
    r=selective_metrics([0.],[2.],[False],[6])
    assert r["coverage"]==0
    assert r["conditional_rmse"] is None
    assert r["total_measurements"]==6


def test_curve_and_invalid_inputs():
    a=risk_coverage([0.,0.],[1.,2.],[.2,.8],[5,5],[0.,.5,1.])
    assert [r["accepted"] for r in a]==[0,1,2]
    with pytest.raises(ValueError):
        selective_metrics([0.],[1.],[True],[0])
    with pytest.raises(ValueError):
        risk_coverage([0.],[1.],[],[5],[1.])
