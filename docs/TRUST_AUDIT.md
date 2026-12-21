# Selective reporting pilot — diffusivity estimates

## Protocol

Retrospective analysis of the archived joint inverse study, without changing its
posterior or acquiring any new synthetic observations. The same 180 synthetic
truths are evaluated by all four inference arms. A policy can report a
diffusivity estimate if its 90% marginal interval is sufficiently narrow.
A second policy additionally requires the probability integral transform (PIT)
of the reserved sixth current measurement to lie in [0.05, 0.95]. The reserved
measurement does not enter the posterior; it is an additional measurement
consumed by the screening rule, so the two policies do not have equal costs.
A width of 1 log10 units (a factor of ten in D between bounds) is illustrative;
0.5 and 1.5 are sensitivity thresholds, not fitted oil tolerances. The archived
campaign was already inspected in earlier studies: this is descriptive,
not a new independent test. No truth, true current, error or coverage flag enters
the screening decision.

Compare unconditional reporting, PIT-only, width-only and combined rules;
report acceptance, conditional RMSE/coverage, mean interval width, and the
fraction of all cases that are both reported and missed by the interval.
Wilson intervals describe finite-case binomial uncertainty within each
scenario; they are not multiplicity-adjusted inference or a safety guarantee.
Empty accepted sets have undefined conditional metrics (JSON null).
Coverage among accepted cases is distinct from coverage on the entire population.

## Measured from the archived records

Joint-closure posterior; width threshold = 1 log10 units. RMSE is in log10(D);
each scenario has 60 cases.

| Scenario | Rule | Accepted | Conditional RMSE | Conditional 90% coverage |
|---|---|---:|---:|---:|
| Matched bank | All | 60 | 0.3587 | 90.0% |
| Matched bank | Width only | 23 | 0.2201 | 95.7% |
| Matched bank | Width + PIT | 21 | 0.2262 | 95.2% |
| Fresh transfer | All | 60 | 0.3518 | 91.7% |
| Fresh transfer | Width only | 25 | 0.2431 | 96.0% |
| Fresh transfer | Width + PIT | 21 | 0.2234 | 95.2% |
| Excluded quartic | All | 60 | 0.3100 | 93.3% |
| Excluded quartic | Width only | 20 | 0.2270 | 95.0% |
| Excluded quartic | Width + PIT | 18 | 0.2256 | 94.4% |

Conditional improvement has a substantial cost: only 30–35% of cases are
reported by the combined rule, and the corresponding Wilson intervals for
conditional coverage are wide (lower bounds 0.74–0.77). PIT alone reports
51–55 cases but does not uniformly lower RMSE (matched-bank and excluded-quartic
RMSE increase). An in-range predictive observation is not a guarantee of
identifiable physical parameters. Do not interpret these numbers as calibrated
abstention, a validated decision threshold, or proof of general robustness.

## Reproduce

From the repository root:

    python scripts/trust_audit.py
    python -m pytest -q tests/test_trust.py

The JSON contains all four arms, three scenarios and eight rules. It verifies
paired keys, reserved-site separation and consistency of stored D scores and
records the SHA256 of the historical input. The original solver is not rerun
by this audit. Next: choose tolerances and measurement costs with an actual
engineering objective before training on independent campaigns, evaluate a
locked policy on new simulated scenarios and investigate empirical oil data.
