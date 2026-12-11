"""Independent summary and pairing checks on committed campaign records.

Does not rerun adaptive policies or Bayesian inference. No dependencies beyond
NumPy/SciPy and the existing model for the independent bulk DNS comparison.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.hydro import friction_factor_model, prandtl_smooth


def audit_study(rows, summary, n, holdout=None):
    groups, truths = defaultdict(list), defaultdict(list)
    for r in rows:
        groups[r['scenario'], r['strategy']].append(r)
        truths[r['scenario'], r['seed']].append(r)
        assert len(r['chosen']) == len(set(r['chosen'])) == 5
        assert all(0 <= j < 25 for j in r['chosen'])
        if holdout is not None:
            assert holdout not in r['chosen']
        np.testing.assert_allclose(np.array(r['mean']) - r['truth'], r['err'], atol=1e-12)
    assert set(groups) == {(s, a) for s, arms in summary.items() for a, v in arms.items()
                           if isinstance(v, dict) and 'rmse' in v}
    for (scenario, seed), rr in truths.items():
        assert len(rr) == sum(isinstance(v,dict) and 'rmse' in v for v in summary[scenario].values())
        np.testing.assert_array_equal([r['truth'] for r in rr], np.tile(rr[0]['truth'], (len(rr), 1)))
        seen = {}
        for r in rr:
            for j, y in zip(r['chosen'], r.get('observations', [])):
                if j in seen:
                    assert y == seen[j]
                seen[j] = y
            if holdout is not None:
                assert r['holdout_y'] == rr[0]['holdout_y']
    out = {}
    for (s, a), rr in sorted(groups.items()):
        assert len(rr) == n and len({r['seed'] for r in rr}) == n
        m = summary[s][a]
        err = np.array([r['err'] for r in rr]); covered = np.array([r['covered90'] for r in rr])
        rmse = np.sqrt(np.mean(err**2, axis=0)); coverage = covered.mean(axis=0)
        np.testing.assert_allclose(rmse, m['rmse'], atol=1e-12)
        np.testing.assert_allclose(coverage, m['coverage90'], atol=1e-12)
        intervals = [binomtest(int(k), n).proportion_ci(method='wilson') for k in covered.sum(axis=0)]
        entry = dict(rmse=rmse.tolist(), coverage90=coverage.tolist(), coverage_wilson95=[[float(i.low),float(i.high)] for i in intervals])
        if 'holdout_logscore' in m:
            logscore = np.mean([r['holdout_logscore_pA'] for r in rr])
            width = np.mean([r['holdout_width90_pA'] for r in rr])
            np.testing.assert_allclose([logscore,width], [m['holdout_logscore'],m['holdout_width90_pA']], atol=1e-12)
            entry.update(holdout_logscore=float(logscore), holdout_width90_pA=float(width))
        if 'mean_entropy_reduction' in m:
            np.testing.assert_allclose(np.mean([r['entropy_reduction'] for r in rr]),m['mean_entropy_reduction'])
        if 'entropy' in m:
            np.testing.assert_allclose(np.mean([r['entropy'] for r in rr]),m['entropy'])
        out.setdefault(s,{})[a] = entry
    return dict(records=len(rows), paired_truths=len(truths), groups=len(groups), metrics=out)


def dns_comparison():
    """Use published global Re pairs; no fit or use of radial scalar data."""
    rows = []
    with (ROOT/'data/dns/pipe_chf_pr1.csv').open() as f:
        for r in csv.DictReader(f):
            re, rt = float(r['Re_b']), float(r['Re_tau'])
            # Darcy f = 8(u_tau/U_b)^2; u_tau/U_b = 2 Re_tau/Re_b.
            ref = 32*(rt/re)**2
            model, rt_model = friction_factor_model(re)
            smooth = prandtl_smooth(re)
            rows.append(dict(case=r['case'], Re_b=re, Re_tau=rt, Re_tau_model=rt_model,
                             darcy_dns=ref, darcy_model=model, darcy_prandtl=smooth,
                             model_error_pct=100*(model/ref-1), prandtl_error_pct=100*(smooth/ref-1)))
    return dict(source='https://newton.dma.uniroma1.it/pipe_prandtl/', scope='CHF Pr=1 global hydrodynamic comparison only; not scalar or charge validation', rows=rows,
                mean_abs_error_pct=float(np.mean([abs(r['model_error_pct']) for r in rows])))


def run():
    paths = ['results/v02/study.json','results/v02/design_trials.json','results/robust_design/study.json','results/discrepancy/study.json','data/dns/pipe_chf_pr1.csv']
    v, vr, r, d = [json.loads((ROOT/p).read_text()) for p in paths[:4]]
    return dict(scope='stored-record audit, no policy rerun',
                inputs_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                v02=audit_study(vr,v['design'],60), robust=audit_study(r['rows'],r['summary'],r['n_per_scenario']),
                discrepancy=audit_study(d['rows'],d['summary'],d['n'],d['holdout']), dns=dns_comparison())


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=ROOT/'results/release/audit.json'); args=p.parse_args()
    result=run(); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:result[k]['records'] for k in ('v02','robust','discrepancy')})
    print('DNS mean absolute relative error (%):',result['dns']['mean_abs_error_pct'])
