"""Three further independent SBC batches (400 each) for the matched model and the
fixed design, to judge whether a single KS p-value near 0.05 is chance.
Writes results/v02/sbc_repeat.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chisquare, kstest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from chargeflow.bayes import Problem, FIXED   # noqa: E402
from run_v02_study import load, simulate      # noqa: E402

if __name__ == "__main__":
    logD, G = load("nominal")
    prob = Problem(logD, G)
    rows, allp, allc = [], [], []
    for seed in (11, 12, 13):
        rng = np.random.default_rng(seed)
        pits, cov = [], []
        for _ in range(400):
            t = prob.sample_prior(rng, 1)[0]
            s = prob.summaries(prob.posterior(simulate(prob, rng, t, None, FIXED)), t)
            pits.append(s["pit"])
            cov.append(s["covered90"])
        pits, cov = np.array(pits), np.array(cov)
        allp.append(pits)
        allc.append(cov)
        rows.append(dict(seed=seed, ks_p=[float(kstest(pits[:, k], "uniform").pvalue) for k in range(2)],
                         chi2_p=[float(chisquare(np.histogram(pits[:, k], bins=10, range=(0, 1))[0]).pvalue) for k in range(2)],
                         coverage90=cov.mean(axis=0).tolist()))
    pooled, pooled_cov = np.vstack(allp), np.vstack(allc)
    out = dict(batches=rows, pooled_n=len(pooled),
               pooled_ks_p=[float(kstest(pooled[:, k], "uniform").pvalue) for k in range(2)],
               pooled_coverage90=pooled_cov.mean(axis=0).tolist())
    (ROOT / "results" / "v02" / "sbc_repeat.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
