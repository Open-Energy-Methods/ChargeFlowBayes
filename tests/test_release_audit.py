"""Run lightweight integrity tests always and full audit when records exist."""
import copy
import json
import pytest
from scripts.release_audit import audit_study, dns_comparison, ROOT, run

HAS_RECORDS = all((ROOT/p).is_file() for p in (
    'results/robust_design/study.json', 'results/discrepancy/study.json'))
requires_records = pytest.mark.skipif(not HAS_RECORDS,
    reason='Full campaign records not yet generated; run full reproduction first')

@requires_records
def test_release_records():
    r=run()
    assert [r[k]['records'] for k in ('v02','robust','discrepancy')] == [360,900,2100]
    assert [r[k]['paired_truths'] for k in ('v02','robust','discrepancy')] == [120,180,300]

@requires_records
def test_pairing_audit_rejects_repeated_measurement():
    d=json.loads((ROOT/'results/discrepancy/study.json').read_text()); rows=copy.deepcopy(d['rows']); rows[0]['chosen'][1]=rows[0]['chosen'][0]
    with pytest.raises(AssertionError): audit_study(rows,d['summary'],d['n'],d['holdout'])

@requires_records
def test_pairing_audit_rejects_holdout_leakage():
    d=json.loads((ROOT/'results/discrepancy/study.json').read_text()); rows=copy.deepcopy(d['rows']); rows[0]['chosen'][0]=d['holdout']
    with pytest.raises(AssertionError): audit_study(rows,d['summary'],d['n'],d['holdout'])

def test_dns_friction_identity():
    for r in dns_comparison()['rows']:
        assert r['darcy_dns'] == pytest.approx(32*(r['Re_tau']/r['Re_b'])**2)
        assert r['darcy_model'] == pytest.approx(32*(r['Re_tau_model']/r['Re_b'])**2,rel=1e-8)
