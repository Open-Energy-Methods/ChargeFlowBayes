"""Check regenerated records against metrics and original hashes from local bundle.

Reference RMSEs rounded to eight decimals. Summary agreement does not prove
per-campaign identity. Original archive remains the source of historical bytes.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = {
    'results/robust_design/study.json': '23b52043602d1a8a792806569ade45a40ce39e2659545e7214f94918f1462b43',
    'results/discrepancy/study.json': '06ccee96b538ccce70e79745a9f328e7faffb86946bf47332caf2f71ead4d3d5',
    'results/scalar_closure/study.json': '4794c2705fa4231eaa63152fb13f426dda9550979ffc243489f84bb57691cc53',
    'results/release/audit.json': 'c22de8e36c30f0b5a8b12541f6c992913f3c8062911cd7e82605085464b1ffbd',
}
def main():
    robust, discrepancy, scalar, audit = [json.loads((ROOT/p).read_text()) for p in ORIGINAL]
    datasets = {'robust': robust, 'discrepancy': discrepancy}
    assert [len(robust['rows']), len(discrepancy['rows'])] == [900, 2100]
    assert robust['fixed'] == discrepancy['fixed'] == [24, 4, 19, 23, 3]
    checks = []
    with (ROOT/'data/reconciliation_reference.csv').open() as f:
        for r in csv.DictReader(f):
            v = datasets[r['study']]['summary'][r['scenario']][r['strategy']]
            target = np.array([float(r['rmse_wall']), float(r['rmse_diffusivity'])])
            counts = np.rint(60*np.array(v['coverage90'])).astype(int)
            expected = [int(r['covered_wall']), int(r['covered_diffusivity'])]
            delta = np.abs(np.asarray(v['rmse'])-target)
            checks.append(dict(study=r['study'], scenario=r['scenario'], strategy=r['strategy'],
                               max_rmse_difference=float(delta.max()), coverage_counts=counts.tolist(),
                               expected_coverage_counts=expected,
                               passed=bool(delta.max() <= 5e-6 and counts.tolist()==expected)))
    assert len(checks) == 50
    scalar_target = [[9.30004661,25.56133831,17.55564889],[4.69527705,31.53900548,3.73779142],[5.57189839,23.54758723,4.02090297]]
    scalar_actual = [[scalar['mean_abs_error_pct'][g][c] for c in ('nominal','cubic','scalar_cubic')]
                     for g in ('UIH_all','UIH_Pr_ge_0.25','CHF_Pr1')]
    scalar_pass = bool(np.allclose(scalar_actual, scalar_target, atol=1e-5, rtol=0))
    dns_pass = abs(audit['dns']['mean_abs_error_pct']-2.1056625851413697) <= 1e-5
    record_pass = [audit[k]['records'] for k in ('v02','robust','discrepancy')] == [360,900,2100]
    hashes = {}
    for p, original in ORIGINAL.items():
        current = hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
        hashes[p] = dict(original_sha256=original, regenerated_sha256=current, byte_identical=current==original)
    result = dict(source_commit='31a66aa0f437d538fbacb6cb08f2511830c0ad46',
                  scope='regenerated records; not an import of the historical Git objects',
                  rmse_tolerance=5e-6, coverage_counts_exact=True, checks=checks,
                  passed_groups=sum(c['passed'] for c in checks), scalar_pass=scalar_pass,
                  dns_pass=dns_pass, record_pass=record_pass, hashes=hashes)
    result['passed'] = all(c['passed'] for c in checks) and scalar_pass and dns_pass and record_pass
    out = ROOT/'results/release/reconciliation.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n')
    print('Reference summary groups passed:', result['passed_groups'], '/ 50')
    print('Scalar / DNS / record checks:', scalar_pass, dns_pass, record_pass)
    print('Byte-identical historical files:', sum(h['byte_identical'] for h in hashes.values()), '/', len(hashes))
    if not result['passed']:
        raise SystemExit('Reference agreement failed; retain artifacts for investigation, do not publish.')
if __name__ == '__main__':
    main()
