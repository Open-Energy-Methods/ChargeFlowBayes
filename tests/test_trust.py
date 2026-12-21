import json
from pathlib import Path
import math
import pytest
from chargeflow.trust import screen_diffusivity
from scripts.trust_audit import audit, wilson


def test_screen_reasons_and_inclusive_boundaries():
    assert screen_diffusivity(1.0, .05).accepted
    assert screen_diffusivity(1.0, .95).accepted
    assert screen_diffusivity(1.1, .01).reasons == ("wide_interval", "predictive_tail")
    assert screen_diffusivity(.8).accepted
    assert not screen_diffusivity(.8, .99).accepted

@pytest.mark.parametrize("width,pit,max_width", [(-1,.5,1),(math.nan,.5,1),
    (1,-.01,1),(1,1.01,1),(1,math.inf,1),(1,.5,0)])
def test_invalid_input(width,pit,max_width):
    with pytest.raises(ValueError):
        screen_diffusivity(width,pit,max_width)


def test_archive_is_paired_and_no_abstention_equals_all():
    root=Path(__file__).resolve().parents[1]
    result=audit(json.loads((root/"results/joint_inverse/study.json").read_text()))
    assert result["source_records"]==720
    assert result["independent_truths"]==180
    assert len(result["rows"])==96
    for r in result["rows"]:
        assert 0<=r["accepted"]<=r["n"]
        assert r["accepted"]+r["rejected"]==r["n"]
        if r["rule"]=="all":
            assert r["accepted"]==60
        if not r["accepted"]:
            assert r["accepted_rmse_log10"] is None
            assert r["accepted_coverage90"] is None
    assert wilson(0,0) is None
    assert wilson(60,60)[1]==1.0


def test_duplicate_rejected():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/"results/joint_inverse/study.json").read_text())
    data["rows"][-1]=data["rows"][0]
    with pytest.raises(ValueError,match="duplicate"):
        audit(data)


def test_committed_summary_matches_recomputed_archive():
    import hashlib
    root=Path(__file__).resolve().parents[1]
    raw=(root/"results/joint_inverse/study.json").read_bytes()
    archived=json.loads((root/"results/trust_audit/summary.json").read_text())
    actual=audit(json.loads(raw))
    assert archived["source_sha256"]==hashlib.sha256(raw).hexdigest()
    for x,y in zip(actual["rows"],archived["rows"],strict=True):
        assert x.keys()==y.keys()
        for k,v in x.items():
            if isinstance(v,float):
                assert y[k]==pytest.approx(v,rel=1e-10,abs=1e-12)
            elif isinstance(v,list):
                assert y[k]==pytest.approx(v,rel=1e-10,abs=1e-12)
            else:
                assert y[k]==v
